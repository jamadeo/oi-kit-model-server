//! Wire types for the subset of the OpenAI HTTP API this server implements.

use serde::Deserialize;
use serde_json::Value;

#[derive(Debug, Deserialize)]
pub struct ChatRequest {
    pub model: String,
    #[serde(default)]
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub tools: Option<Vec<ToolDef>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub max_tokens: Option<i32>,
    #[serde(default)]
    pub max_completion_tokens: Option<i32>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    /// llama.cpp-style chat template controls, e.g. `{"enable_thinking": false}`.
    #[serde(default)]
    pub chat_template_kwargs: Option<Value>,
    #[serde(default)]
    pub enable_thinking: Option<bool>,
}

impl ChatRequest {
    pub fn wants_stream(&self) -> bool {
        self.stream.unwrap_or(false)
    }

    pub fn include_usage(&self) -> bool {
        self.stream_options
            .as_ref()
            .and_then(|options| options.include_usage)
            .unwrap_or(false)
    }

    pub fn max_output_tokens(&self) -> Option<i32> {
        self.max_completion_tokens.or(self.max_tokens)
    }

    /// Thinking is opt-in: goose's own `OpenAiProvider` does the same, so a
    /// plain OpenAI client gets fast, predictable answers. `reasoning_effort`
    /// (any value other than `none`), `enable_thinking`, or an explicit
    /// `chat_template_kwargs.enable_thinking` turn it on.
    pub fn enable_thinking(&self) -> bool {
        if let Some(explicit) = self.enable_thinking {
            return explicit;
        }
        if let Some(explicit) = self
            .chat_template_kwargs
            .as_ref()
            .and_then(|kwargs| kwargs.get("enable_thinking"))
            .and_then(Value::as_bool)
        {
            return explicit;
        }
        match self.reasoning_effort.as_deref() {
            Some("none") | Some("minimal") | None => false,
            Some(_) => true,
        }
    }
}

#[derive(Debug, Default, Deserialize)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: Option<bool>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<MessageContentIn>,
    #[serde(default)]
    pub tool_calls: Option<Vec<ToolCallIn>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum MessageContentIn {
    Text(String),
    Parts(Vec<ContentPartIn>),
}

impl MessageContentIn {
    /// Flatten to plain text. Non-text parts are reported as a short marker so
    /// a text-only local model still sees that something was attached.
    pub fn to_text(&self) -> String {
        match self {
            MessageContentIn::Text(text) => text.clone(),
            MessageContentIn::Parts(parts) => {
                let mut out = String::new();
                for part in parts {
                    match part {
                        ContentPartIn::Text { text } => {
                            if !out.is_empty() {
                                out.push('\n');
                            }
                            out.push_str(text);
                        }
                        ContentPartIn::Other { kind } => {
                            if !out.is_empty() {
                                out.push('\n');
                            }
                            out.push_str(&format!("[{kind} content omitted]"));
                        }
                    }
                }
                out
            }
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum ContentPartIn {
    Text { text: String },
    Other { #[serde(rename = "type")] kind: String },
}

#[derive(Debug, Clone, Deserialize)]
pub struct ToolCallIn {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub function: ToolCallFunctionIn,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct ToolCallFunctionIn {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub arguments: Option<Value>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ToolDef {
    #[serde(default, rename = "type")]
    pub kind: Option<String>,
    pub function: FunctionDef,
}

#[derive(Debug, Clone, Deserialize)]
pub struct FunctionDef {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub parameters: Option<Value>,
}

pub fn error_body(message: impl Into<String>, kind: &str, code: Option<&str>) -> Value {
    serde_json::json!({
        "error": {
            "message": message.into(),
            "type": kind,
            "param": Value::Null,
            "code": code,
        }
    })
}
