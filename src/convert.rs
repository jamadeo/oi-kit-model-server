//! Translation between OpenAI wire types and oi-kit provider types.

use std::sync::Arc;

use oi_kit_provider_types::conversation::message::{Message, MessageContentBlock};
use rmcp::model::{CallToolRequestParams, CallToolResult, ContentBlock, Tool};
use serde_json::{json, Map, Value};

use crate::openai::{ChatMessage, MessageContentIn, ToolDef};

/// Split an incoming OpenAI conversation into the provider's separate system
/// prompt and message list. `Err` carries a client-facing validation message.
pub fn to_provider_messages(
    messages: &[ChatMessage],
) -> Result<(String, Vec<Message>), String> {
    let mut system_parts: Vec<String> = Vec::new();
    let mut out: Vec<Message> = Vec::new();

    for message in messages {
        match message.role.as_str() {
            "system" | "developer" => {
                if let Some(content) = &message.content {
                    let text = content.to_text();
                    if !text.trim().is_empty() {
                        system_parts.push(text);
                    }
                }
            }
            "user" => {
                let text = message
                    .content
                    .as_ref()
                    .map(MessageContentIn::to_text)
                    .unwrap_or_default();
                out.push(Message::user().with_text(text));
            }
            "assistant" => {
                let mut msg = Message::assistant();
                let text = message
                    .content
                    .as_ref()
                    .map(MessageContentIn::to_text)
                    .unwrap_or_default();
                if !text.is_empty() {
                    msg = msg.with_text(text);
                }
                for call in message.tool_calls.iter().flatten() {
                    let id = call
                        .id
                        .clone()
                        .unwrap_or_else(|| format!("call_{}", uuid::Uuid::new_v4()));
                    let name = call.function.name.clone();
                    let arguments = arguments_to_object(call.function.arguments.as_ref())?;
                    msg = msg.with_tool_request(
                        id,
                        Ok(CallToolRequestParams::new(name).with_arguments(arguments)),
                    );
                }
                if !msg.content.is_empty() {
                    out.push(msg);
                }
            }
            "tool" => {
                let id = message
                    .tool_call_id
                    .clone()
                    .ok_or_else(|| "tool message is missing tool_call_id".to_string())?;
                let text = message
                    .content
                    .as_ref()
                    .map(MessageContentIn::to_text)
                    .unwrap_or_default();
                out.push(
                    Message::user()
                        .with_tool_response(id, Ok(CallToolResult::success(vec![ContentBlock::text(text)]))),
                );
            }
            other => return Err(format!("unsupported message role '{other}'")),
        }
    }

    Ok((system_parts.join("\n\n"), out))
}

fn arguments_to_object(arguments: Option<&Value>) -> Result<Map<String, Value>, String> {
    match arguments {
        None | Some(Value::Null) => Ok(Map::new()),
        Some(Value::Object(map)) => Ok(map.clone()),
        Some(Value::String(raw)) => {
            if raw.trim().is_empty() {
                return Ok(Map::new());
            }
            match serde_json::from_str::<Value>(raw) {
                Ok(Value::Object(map)) => Ok(map),
                Ok(_) => Err("tool call arguments must be a JSON object".to_string()),
                Err(err) => Err(format!("tool call arguments are not valid JSON: {err}")),
            }
        }
        Some(_) => Err("tool call arguments must be a JSON object".to_string()),
    }
}

pub fn to_provider_tools(tools: Option<&Vec<ToolDef>>) -> Vec<Tool> {
    let mut out = Vec::new();
    for def in tools.into_iter().flatten() {
        if def.kind.as_deref().is_some_and(|kind| kind != "function") {
            continue;
        }
        let schema = match &def.function.parameters {
            Some(Value::Object(map)) => map.clone(),
            _ => {
                let mut map = Map::new();
                map.insert("type".to_string(), json!("object"));
                map.insert("properties".to_string(), json!({}));
                map
            }
        };
        out.push(Tool::new(
            def.function.name.clone(),
            def.function.description.clone().unwrap_or_default(),
            Arc::new(schema),
        ));
    }
    out
}

#[derive(Debug, Clone)]
pub enum Delta {
    Text(String),
    Reasoning(String),
    ToolCall {
        id: String,
        name: String,
        arguments: String,
    },
}

/// Flatten one streamed provider message into ordered OpenAI deltas.
/// System notifications, errors, and other non-model content are dropped.
pub fn deltas_from_message(message: &Message) -> Vec<Delta> {
    let mut out = Vec::new();
    for content in &message.content {
        match content {
            MessageContentBlock::Text(text) => {
                if !text.text.is_empty() {
                    out.push(Delta::Text(text.text.clone()));
                }
            }
            MessageContentBlock::Thinking(thinking) => {
                if !thinking.thinking.is_empty() {
                    out.push(Delta::Reasoning(thinking.thinking.clone()));
                }
            }
            MessageContentBlock::ToolRequest(request) => {
                if let Ok(call) = &request.tool_call {
                    let arguments = call
                        .arguments
                        .as_ref()
                        .map(|map| Value::Object(map.clone()).to_string())
                        .unwrap_or_else(|| "{}".to_string());
                    out.push(Delta::ToolCall {
                        id: request.id.clone(),
                        name: call.name.to_string(),
                        arguments,
                    });
                }
            }
            _ => {}
        }
    }
    out
}

pub fn usage_json(usage: &oi_kit_provider_types::conversation::token_usage::Usage) -> Value {
    json!({
        "prompt_tokens": usage.input_tokens.unwrap_or(0),
        "completion_tokens": usage.output_tokens.unwrap_or(0),
        "total_tokens": usage.total_tokens.unwrap_or(0),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::openai::{ChatMessage, ContentPartIn, FunctionDef, MessageContentIn, ToolCallFunctionIn, ToolCallIn};

    fn message(role: &str, content: Option<MessageContentIn>) -> ChatMessage {
        ChatMessage {
            role: role.to_string(),
            content,
            tool_calls: None,
            tool_call_id: None,
        }
    }

    #[test]
    fn splits_system_prompt_and_maps_roles() {
        let input = vec![
            message("system", Some(MessageContentIn::Text("be brief".into()))),
            message("user", Some(MessageContentIn::Text("hi".into()))),
            ChatMessage {
                role: "assistant".into(),
                content: Some(MessageContentIn::Text("checking".into())),
                tool_calls: Some(vec![ToolCallIn {
                    id: Some("call_1".into()),
                    function: ToolCallFunctionIn {
                        name: "shell".into(),
                        arguments: Some(Value::String("{\"cmd\":\"ls\"}".into())),
                    },
                }]),
                tool_call_id: None,
            },
            ChatMessage {
                role: "tool".into(),
                content: Some(MessageContentIn::Text("a.txt".into())),
                tool_calls: None,
                tool_call_id: Some("call_1".into()),
            },
        ];

        let (system, messages) = to_provider_messages(&input).unwrap();
        assert_eq!(system, "be brief");
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[0].role, rmcp::model::Role::User);
        assert_eq!(messages[1].role, rmcp::model::Role::Assistant);
        assert!(matches!(
            messages[1].content[1],
            MessageContentBlock::ToolRequest(_)
        ));
        assert!(matches!(
            messages[2].content[0],
            MessageContentBlock::ToolResponse(_)
        ));
    }

    #[test]
    fn rejects_unknown_role() {
        let input = vec![message("narrator", Some(MessageContentIn::Text("x".into())))];
        assert!(to_provider_messages(&input).is_err());
    }

    #[test]
    fn content_parts_flatten_to_text() {
        let content = MessageContentIn::Parts(vec![
            ContentPartIn::Text { text: "a".into() },
            ContentPartIn::Other { kind: "image_url".into() },
        ]);
        assert_eq!(content.to_text(), "a\n[image_url content omitted]");
    }

    #[test]
    fn maps_function_definitions_to_tools() {
        let defs = vec![ToolDef {
            kind: Some("function".into()),
            function: FunctionDef {
                name: "shell".into(),
                description: Some("run a command".into()),
                parameters: Some(json!({"type": "object", "properties": {"cmd": {"type": "string"}}})),
            },
        }];
        let tools = to_provider_tools(Some(&defs));
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "shell");
        assert_eq!(tools[0].input_schema["type"], "object");
    }

    #[test]
    fn flattens_streamed_message_into_deltas() {
        let msg = Message::assistant()
            .with_thinking("hmm", "")
            .with_text("hello")
            .with_tool_request(
                "call_1",
                Ok(CallToolRequestParams::new("shell")
                    .with_arguments(Map::from_iter([("cmd".to_string(), json!("ls"))]))),
            );
        let deltas = deltas_from_message(&msg);
        assert!(matches!(deltas[0], Delta::Reasoning(_)));
        assert!(matches!(deltas[1], Delta::Text(_)));
        match &deltas[2] {
            Delta::ToolCall { id, name, arguments } => {
                assert_eq!(id, "call_1");
                assert_eq!(name, "shell");
                assert_eq!(arguments, "{\"cmd\":\"ls\"}");
            }
            other => panic!("unexpected delta: {other:?}"),
        }
    }
}
