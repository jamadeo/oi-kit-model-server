//! OpenAI-shaped HTTP server for `oi-kit-local-inference`.
//!
//! Endpoints:
//!   GET  /healthz
//!   GET  /v1/models
//!   POST /v1/chat/completions   (streaming and non-streaming)

mod convert;
mod openai;

use std::path::PathBuf;
use std::sync::{Arc, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use clap::Parser;
use futures::StreamExt;
use oi_kit_local_inference::config_resolver::set_model_settings_resolver;
use oi_kit_local_inference::model::ModelSettings;
use oi_kit_local_inference::LocalInferenceProvider;
use oi_kit_provider_types::base::Provider;
use oi_kit_provider_types::model::ModelConfig;
use serde_json::{json, Value};
use tower_http::trace::TraceLayer;
use tracing::{error, info};

use crate::openai::{error_body, ChatRequest};

#[derive(Parser, Debug)]
#[command(name = "oi-kit-model-server", about = "OpenAI-compatible model server over oi-kit-local-inference")]
struct Args {
    /// Address to bind.
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    /// Port to bind.
    #[arg(long, default_value_t = 8080)]
    port: u16,
    /// Model mapping as `id=path`, repeatable. Example:
    /// --model qwen3.5-9b=/models/Qwen3.5-9B-Q4_K_M.gguf
    #[arg(long = "model", value_name = "ID=PATH")]
    models: Vec<String>,
    /// Convenience single-model path (id from --model-id).
    #[arg(long, env = "OI_KIT_MODEL_PATH")]
    model_path: Option<PathBuf>,
    /// Model id for --model-path.
    #[arg(long, default_value = "qwen3.5-9b")]
    model_id: String,
    /// If set, require `Authorization: Bearer <key>`.
    #[arg(long)]
    api_key: Option<String>,
    /// Layers offloaded to Metal (llama.cpp `n_gpu_layers`). 999 = all.
    #[arg(long, default_value_t = 999)]
    gpu_layers: u32,
    /// Enable llama.cpp flash attention.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    flash_attention: bool,
    /// Prompt batch size (llama.cpp `n_batch`).
    #[arg(long, default_value_t = 1024)]
    n_batch: u32,
    /// Worker threads for generation.
    #[arg(long)]
    n_threads: Option<i32>,
}

#[derive(Debug, Clone)]
struct PerfConfig {
    gpu_layers: u32,
    flash_attention: bool,
    n_batch: u32,
    n_threads: Option<i32>,
}

static PERF: OnceLock<PerfConfig> = OnceLock::new();

/// `oi-kit-local-inference` resolves per-model llama.cpp settings through this
/// public hook. Without a resolver every field is `None`, which leaves
/// llama.cpp at `n_gpu_layers = 0` (CPU inference).
fn resolve_model_settings(_model_id: &str) -> anyhow::Result<Option<ModelSettings>> {
    let Some(perf) = PERF.get() else {
        return Ok(None);
    };
    Ok(Some(ModelSettings {
        n_gpu_layers: Some(perf.gpu_layers),
        flash_attention: Some(perf.flash_attention),
        n_batch: Some(perf.n_batch),
        n_threads: perf.n_threads,
        ..Default::default()
    }))
}

#[derive(Debug, Clone)]
struct ModelEntry {
    id: String,
    path: PathBuf,
    context_limit: usize,
}

struct AppState {
    provider: LocalInferenceProvider,
    models: Vec<ModelEntry>,
    api_key: Option<String>,
}

impl AppState {
    fn resolve(&self, requested: &str) -> Option<&ModelEntry> {
        self.models
            .iter()
            .find(|entry| entry.id == requested)
            // Also accept the exact path as a model id.
            .or_else(|| {
                let path = PathBuf::from(requested);
                self.models.iter().find(|entry| entry.path == path)
            })
    }
}

fn parse_models(args: &Args) -> anyhow::Result<Vec<ModelEntry>> {
    let mut entries = Vec::new();
    for spec in &args.models {
        let (id, path) = spec
            .split_once('=')
            .ok_or_else(|| anyhow::anyhow!("--model must be ID=PATH, got '{spec}'"))?;
        entries.push(make_entry(id.to_string(), PathBuf::from(path))?);
    }
    if let Some(path) = &args.model_path {
        if !entries.iter().any(|entry| entry.id == args.model_id) {
            entries.push(make_entry(args.model_id.clone(), path.clone())?);
        }
    }
    if entries.is_empty() {
        anyhow::bail!(
            "no models configured; pass --model ID=PATH (or --model-path / OI_KIT_MODEL_PATH)"
        );
    }
    Ok(entries)
}

fn make_entry(id: String, path: PathBuf) -> anyhow::Result<ModelEntry> {
    let canonical = path.canonicalize().map_err(|err| {
        anyhow::anyhow!("model path '{}' is not readable: {err}", path.display())
    })?;
    let context_limit = oi_kit_local_inference::local_context_limit(
        canonical.to_str().unwrap_or_default(),
    )
    .unwrap_or(32_768);
    Ok(ModelEntry {
        id,
        path: canonical,
        context_limit,
    })
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn authorized(state: &AppState, headers: &HeaderMap) -> bool {
    let Some(expected) = &state.api_key else {
        return true;
    };
    let Some(value) = headers.get(axum::http::header::AUTHORIZATION) else {
        return false;
    };
    value
        .to_str()
        .map(|value| value.strip_prefix("Bearer ").unwrap_or(value) == expected)
        .unwrap_or(false)
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info,oi_kit_model_server=debug".into()),
        )
        .init();

    let args = Args::parse();
    let _ = PERF.set(PerfConfig {
        gpu_layers: args.gpu_layers,
        flash_attention: args.flash_attention,
        n_batch: args.n_batch,
        n_threads: args.n_threads,
    });
    set_model_settings_resolver(resolve_model_settings);
    let models = parse_models(&args)?;
    for entry in &models {
        info!(id = %entry.id, path = %entry.path.display(), context_limit = entry.context_limit, "model registered");
    }

    let provider = LocalInferenceProvider::from_env()
        .await
        .map_err(|err| anyhow::anyhow!("failed to initialize local inference runtime: {err}"))?;

    let state = Arc::new(AppState {
        provider,
        models,
        api_key: args.api_key.clone(),
    });

    let app = Router::new()
        .route("/healthz", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .layer(TraceLayer::new_for_http())
        .with_state(state);

    let addr = format!("{}:{}", args.host, args.port);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    info!("listening on http://{addr}");
    axum::serve(listener, app).await?;
    Ok(())
}

/// `tool_choice: "none"` drops tool definitions entirely; a specific-function
/// object narrows the list to that function.
fn apply_tool_choice(
    mut tools: Vec<rmcp::model::Tool>,
    tool_choice: Option<&Value>,
) -> Vec<rmcp::model::Tool> {
    match tool_choice {
        Some(Value::String(choice)) if choice == "none" => tools.clear(),
        Some(Value::Object(choice)) => {
            if let Some(name) = choice
                .get("function")
                .and_then(|function| function.get("name"))
                .and_then(Value::as_str)
            {
                tools.retain(|tool| tool.name.as_ref() == name);
            }
        }
        _ => {}
    }
    tools
}

async fn health() -> Json<Value> {
    Json(json!({"status": "ok"}))
}

async fn list_models(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
    if !authorized(&state, &headers) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(error_body("invalid api key", "authentication_error", None)),
        )
            .into_response();
    }
    let created = now_secs();
    let data: Vec<Value> = state
        .models
        .iter()
        .map(|entry| {
            json!({
                "id": entry.id,
                "object": "model",
                "created": created,
                "owned_by": "oi-kit-local-inference",
                "context_length": entry.context_limit,
            })
        })
        .collect();
    Json(json!({"object": "list", "data": data})).into_response()
}

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(request): Json<ChatRequest>,
) -> Response {
    if !authorized(&state, &headers) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(error_body("invalid api key", "authentication_error", None)),
        )
            .into_response();
    }

    let Some(entry) = state.resolve(&request.model).cloned() else {
        let known: Vec<&str> = state.models.iter().map(|model| model.id.as_str()).collect();
        return (
            StatusCode::NOT_FOUND,
            Json(error_body(
                format!(
                    "model '{}' is not loaded by this server (available: {})",
                    request.model,
                    known.join(", ")
                ),
                "invalid_request_error",
                Some("model_not_found"),
            )),
        )
            .into_response();
    };

    let (system, messages) = match convert::to_provider_messages(&request.messages) {
        Ok(converted) => converted,
        Err(message) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(error_body(message, "invalid_request_error", None)),
            )
                .into_response();
        }
    };
    let tools = convert::to_provider_tools(request.tools.as_ref());
    let tools = apply_tool_choice(tools, request.tool_choice.as_ref());

    let model_path = entry.path.to_string_lossy().to_string();
    let mut config = ModelConfig::new(&model_path)
        .with_temperature(request.temperature)
        .with_max_tokens(request.max_output_tokens())
        .with_context_limit(Some(entry.context_limit));
    {
        let mut params = std::collections::HashMap::new();
        params.insert(
            "enable_thinking".to_string(),
            Value::Bool(request.enable_thinking()),
        );
        config.request_params = Some(params);
    }

    let provider_stream = match state
        .provider
        .stream(&config, &system, &messages, &tools)
        .await
    {
        Ok(stream) => stream,
        Err(err) => {
            error!(error = %err, "provider stream failed to start");
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(error_body(
                    format!("local inference error: {err}"),
                    "server_error",
                    None,
                )),
            )
                .into_response();
        }
    };

    let response_id = format!("chatcmpl-{}", uuid::Uuid::new_v4().simple());
    let created = now_secs();
    let model_id = entry.id.clone();

    if request.wants_stream() {
        let include_usage = request.include_usage();
        let started = std::time::Instant::now();
        let log_model = model_id.clone();
        let event_stream = async_stream::stream! {
            let mut provider_stream = provider_stream;
            let mut first_delta_at: Option<std::time::Instant> = None;
            let mut role_sent = false;
            let mut tool_index: i32 = 0;
            let mut saw_tool_calls = false;
            let mut usage_chunk: Option<Value> = None;
            let mut failure: Option<String> = None;

            while let Some(item) = provider_stream.next().await {
                match item {
                    Ok((message, usage)) => {
                        if let Some(usage) = usage {
                            usage_chunk = Some(convert::usage_json(&usage.usage));
                        }
                        let Some(message) = message else { continue };
                        let deltas = convert::deltas_from_message(&message);
                        if deltas.is_empty() {
                            continue;
                        }
                        if first_delta_at.is_none() {
                            first_delta_at = Some(std::time::Instant::now());
                        }
                        if !role_sent {
                            role_sent = true;
                            let chunk = json!({
                                "id": response_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": Value::Null}],
                            });
                            yield Ok::<Event, std::convert::Infallible>(Event::default().data(chunk.to_string()));
                        }
                        for delta in deltas {
                            let delta_json = match delta {
                                convert::Delta::Text(text) => json!({"content": text}),
                                convert::Delta::Reasoning(text) => json!({"reasoning_content": text}),
                                convert::Delta::ToolCall { id, name, arguments } => {
                                    saw_tool_calls = true;
                                    let index = tool_index;
                                    tool_index += 1;
                                    json!({"tool_calls": [{
                                        "index": index,
                                        "id": id,
                                        "type": "function",
                                        "function": {"name": name, "arguments": arguments},
                                    }]})
                                }
                            };
                            let chunk = json!({
                                "id": response_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [{"index": 0, "delta": delta_json, "finish_reason": Value::Null}],
                            });
                            yield Ok(Event::default().data(chunk.to_string()));
                        }
                    }
                    Err(err) => {
                        failure = Some(err.to_string());
                        break;
                    }
                }
            }

            let failed = failure.is_some();
            match failure {
                Some(ref message) => {
                    let body = error_body(format!("local inference error: {message}"), "server_error", None);
                    yield Ok(Event::default().data(body.to_string()));
                }
                None => {
                    let finish_reason = if saw_tool_calls { "tool_calls" } else { "stop" };
                    let chunk = json!({
                        "id": response_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                    });
                    yield Ok(Event::default().data(chunk.to_string()));

                    if include_usage {
                        let usage = usage_chunk.clone().unwrap_or_else(|| json!({
                            "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0
                        }));
                        let chunk = json!({
                            "id": response_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [],
                            "usage": usage,
                        });
                        yield Ok(Event::default().data(chunk.to_string()));
                    }
                }
            }

            let total = started.elapsed().as_secs_f64();
            let ttft = first_delta_at
                .map(|at| at.duration_since(started).as_secs_f64())
                .unwrap_or(total);
            match &usage_chunk {
                Some(usage) => info!(
                    model = %log_model,
                    prompt_tokens = usage["prompt_tokens"].as_u64().unwrap_or(0),
                    completion_tokens = usage["completion_tokens"].as_u64().unwrap_or(0),
                    ttft_s = format_args!("{ttft:.2}"),
                    total_s = format_args!("{total:.2}"),
                    finish_reason = if saw_tool_calls { "tool_calls" } else if failed { "error" } else { "stop" },
                    "request complete"
                ),
                None => info!(
                    model = %log_model,
                    ttft_s = format_args!("{ttft:.2}"),
                    total_s = format_args!("{total:.2}"),
                    failed = failure.is_some(),
                    "request complete (no usage)"
                ),
            }

            yield Ok(Event::default().data("[DONE]"));
        };

        Sse::new(event_stream)
            .keep_alive(KeepAlive::default())
            .into_response()
    } else {
        let started = std::time::Instant::now();
        let mut provider_stream = provider_stream;
        let mut text = String::new();
        let mut reasoning = String::new();
        let mut tool_calls: Vec<Value> = Vec::new();
        let mut usage = Value::Null;

        while let Some(item) = provider_stream.next().await {
            match item {
                Ok((message, maybe_usage)) => {
                    if let Some(usage_item) = maybe_usage {
                        usage = convert::usage_json(&usage_item.usage);
                    }
                    let Some(message) = message else { continue };
                    for delta in convert::deltas_from_message(&message) {
                        match delta {
                            convert::Delta::Text(chunk) => text.push_str(&chunk),
                            convert::Delta::Reasoning(chunk) => reasoning.push_str(&chunk),
                            convert::Delta::ToolCall { id, name, arguments } => {
                                tool_calls.push(json!({
                                    "id": id,
                                    "type": "function",
                                    "function": {"name": name, "arguments": arguments},
                                }));
                            }
                        }
                    }
                }
                Err(err) => {
                    error!(error = %err, "provider stream failed");
                    return (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(error_body(
                            format!("local inference error: {err}"),
                            "server_error",
                            None,
                        )),
                    )
                        .into_response();
                }
            }
        }

        info!(
            model = %model_id,
            prompt_tokens = usage["prompt_tokens"].as_u64().unwrap_or(0),
            completion_tokens = usage["completion_tokens"].as_u64().unwrap_or(0),
            total_s = format_args!("{:.2}", started.elapsed().as_secs_f64()),
            "request complete (non-streaming)"
        );

        let finish_reason = if tool_calls.is_empty() { "stop" } else { "tool_calls" };
        let mut message = serde_json::Map::new();
        message.insert("role".to_string(), json!("assistant"));
        message.insert(
            "content".to_string(),
            if text.is_empty() {
                Value::Null
            } else {
                Value::String(text)
            },
        );
        if !reasoning.is_empty() {
            message.insert("reasoning_content".to_string(), Value::String(reasoning));
        }
        if !tool_calls.is_empty() {
            message.insert("tool_calls".to_string(), Value::Array(tool_calls));
        }

        Json(json!({
            "id": response_id,
            "object": "chat.completion",
            "created": created,
            "model": model_id,
            "choices": [{
                "index": 0,
                "message": Value::Object(message),
                "finish_reason": finish_reason,
                "logprobs": Value::Null,
            }],
            "usage": usage,
        }))
        .into_response()
    }
}
