use futures_util::StreamExt;
use vv_llm::{
    chat_clients::{
        create_chat_client, create_chat_client_from_resolved, AnthropicChatClient,
        GoogleAccessTokenProvider, OpenAiCompatibleChatClient,
    },
    BackendType, ChatClient, ChatRequest, ChatRequestOptions, ChatStreamDelta, ChatTool,
    EndpointBinding, EndpointConfig, Message, MessageContent, MessageRole, ModelConfig,
    ResolvedModelConfig, ToolCall,
};

#[test]
fn openai_compatible_adapter_builds_json_request_shape() {
    let client = OpenAiCompatibleChatClient::new("gpt-4o", "https://api.openai.com/v1", "sk-test");
    let request = ChatRequest {
        model: "gpt-4o".to_string(),
        messages: vec![Message::text(MessageRole::User, "hello")],
        options: Default::default(),
        tools: Vec::new(),
        tool_choice: None,
        extra_body: serde_json::Value::Null,
        extensions: Default::default(),
    };

    let json = client.to_openai_json(&request).unwrap();
    assert_eq!(json["model"], "gpt-4o");
    assert_eq!(json["messages"][0]["role"], "user");
    assert_eq!(json["messages"][0]["content"], "hello");
}

#[test]
fn factory_routes_anthropic_to_anthropic_adapter() {
    let client = create_chat_client(
        BackendType::Anthropic,
        "claude-3-5-sonnet-latest",
        "https://api.anthropic.com",
        "sk-test",
    );
    assert_eq!(client.provider_name(), "anthropic");
}

#[test]
fn factory_routes_anthropic_bedrock_endpoint_to_bedrock_adapter() {
    let client = create_chat_client_from_resolved(ResolvedModelConfig {
        backend: "anthropic".to_string(),
        model: ModelConfig {
            id: "claude-sonnet".to_string(),
            enabled: true,
            endpoints: vec![EndpointBinding::Id("bedrock-anthropic".to_string())],
            context_length: None,
            max_output_tokens: None,
            function_call_available: Some(true),
            response_format_available: Some(false),
            native_multimodal: Some(true),
            max_image_dimension: None,
            protocol: None,
            dimensions: None,
            default_top_n: None,
            request_mapping: None,
            response_mapping: None,
            extra: Default::default(),
        },
        model_id: "global.anthropic.claude-sonnet".to_string(),
        endpoint: EndpointConfig {
            id: "bedrock-anthropic".to_string(),
            enabled: true,
            api_base: Some("https://bedrock-runtime.us-east-1.amazonaws.com".to_string()),
            api_key: None,
            organization: None,
            response_api: false,
            endpoint_type: Some("anthropic_bedrock".to_string()),
            region: Some("us-east-1".to_string()),
            is_azure: false,
            is_bedrock: true,
            is_vertex: false,
            credentials: serde_json::json!({"access_key":"AKIA_TEST","secret_key":"SECRET_TEST"}),
            rpm: 60,
            tpm: 300_000,
            concurrent_requests: 20,
            proxy: None,
            headers: None,
            access_token: None,
            access_token_expires_at: None,
            extra: Default::default(),
        },
    })
    .unwrap();

    assert_eq!(client.provider_name(), "anthropic-bedrock");
}

#[test]
fn factory_routes_openai_vertex_endpoint_to_vertex_adapter() {
    let client = create_chat_client_from_resolved(ResolvedModelConfig {
        backend: "openai".to_string(),
        model: ModelConfig {
            id: "google/gemini-2.5-flash".to_string(),
            enabled: true,
            endpoints: vec![EndpointBinding::Id("vertex-openai".to_string())],
            context_length: None,
            max_output_tokens: None,
            function_call_available: Some(true),
            response_format_available: Some(false),
            native_multimodal: Some(true),
            max_image_dimension: None,
            protocol: None,
            dimensions: None,
            default_top_n: None,
            request_mapping: None,
            response_mapping: None,
            extra: Default::default(),
        },
        model_id: "google/gemini-2.5-flash".to_string(),
        endpoint: EndpointConfig {
            id: "vertex-openai".to_string(),
            enabled: true,
            api_base: Some("https://aiplatform.googleapis.com/v1beta1/projects/p/locations/us-central1/endpoints/openapi".to_string()),
            api_key: None,
            organization: None,
            response_api: false,
            endpoint_type: Some("openai_vertex".to_string()),
            region: Some("us-central1".to_string()),
            is_azure: false,
            is_bedrock: false,
            is_vertex: true,
            credentials: serde_json::json!({"access_token":"cached-token","access_token_expires_at":4102444800.0}),
            rpm: 60,
            tpm: 300_000,
            concurrent_requests: 20,
            proxy: None,
            headers: None,
            access_token: None,
            access_token_expires_at: None,
            extra: Default::default(),
        },
    })
    .unwrap();

    assert_eq!(client.provider_name(), "openai-vertex");
}

#[test]
fn openai_compatible_adapter_maps_system_assistant_tool_and_options() {
    let client =
        OpenAiCompatibleChatClient::new("fallback-model", "https://api.openai.com/v1", "sk-test");
    let request = ChatRequest {
        model: "".to_string(),
        messages: vec![
            Message::text(MessageRole::System, "system"),
            Message::text(MessageRole::Assistant, "assistant"),
            Message {
                role: MessageRole::Tool,
                content: vec![MessageContent::text("tool result")],
                name: None,
                tool_call_id: Some("call-1".to_string()),
                tool_calls: Vec::new(),
                reasoning_content: None,
                extensions: Default::default(),
            },
        ],
        options: ChatRequestOptions {
            temperature: Some(0.2),
            max_tokens: Some(64),
            stream: Some(true),
            ..Default::default()
        },
        tools: Vec::new(),
        tool_choice: None,
        extra_body: serde_json::Value::Null,
        extensions: Default::default(),
    };

    let json = client.to_openai_json(&request).unwrap();

    assert_eq!(json["model"], "fallback-model");
    assert_eq!(json["messages"][0]["role"], "system");
    assert_eq!(json["messages"][1]["role"], "assistant");
    assert_eq!(json["messages"][1]["content"], "assistant");
    assert_eq!(json["messages"][2]["role"], "tool");
    assert_eq!(json["messages"][2]["tool_call_id"], "call-1");
    let temperature = json["temperature"].as_f64().unwrap();
    assert!((temperature - 0.2).abs() < 0.000_001);
    assert_eq!(json["max_tokens"], 64);
    assert_eq!(json["stream"], true);
}

#[test]
fn openai_compatible_adapter_serializes_assistant_content_by_message_shape() {
    let client =
        OpenAiCompatibleChatClient::new("fallback-model", "https://api.openai.com/v1", "sk-test");
    let request = ChatRequest {
        model: "deepseek-v4-pro".to_string(),
        messages: vec![
            Message::text(MessageRole::Assistant, "visible answer"),
            Message {
                role: MessageRole::Assistant,
                content: Vec::new(),
                name: None,
                tool_call_id: None,
                tool_calls: Vec::new(),
                reasoning_content: Some("hidden reasoning".to_string()),
                extensions: Default::default(),
            },
            Message {
                role: MessageRole::Assistant,
                content: Vec::new(),
                name: None,
                tool_call_id: None,
                tool_calls: Vec::new(),
                reasoning_content: None,
                extensions: Default::default(),
            },
            Message {
                role: MessageRole::Assistant,
                content: Vec::new(),
                name: None,
                tool_call_id: None,
                tool_calls: vec![ToolCall {
                    id: "call_1".to_string(),
                    name: "lookup".to_string(),
                    arguments: r#"{"query":"rust"}"#.to_string(),
                    index: None,
                    extra_content: None,
                    extensions: Default::default(),
                }],
                reasoning_content: None,
                extensions: Default::default(),
            },
        ],
        options: Default::default(),
        tools: Vec::new(),
        tool_choice: None,
        extra_body: serde_json::Value::Null,
        extensions: Default::default(),
    };

    let json = client.to_openai_json(&request).unwrap();
    let messages = json["messages"].as_array().expect("messages array");

    assert_eq!(
        messages[0].get("content"),
        Some(&serde_json::json!("visible answer"))
    );
    assert_eq!(messages[1].get("content"), Some(&serde_json::json!("")));
    assert_eq!(
        messages[1].get("reasoning_content"),
        Some(&serde_json::json!("hidden reasoning"))
    );
    assert_eq!(messages[2].get("content"), Some(&serde_json::json!("")));
    assert!(messages[3].get("content").is_none());
    assert_eq!(messages[3]["tool_calls"][0]["function"]["name"], "lookup");
}

#[test]
fn openai_compatible_adapter_maps_python_style_chat_options() {
    let client =
        OpenAiCompatibleChatClient::new("fallback-model", "https://api.openai.com/v1", "sk-test");
    let request = ChatRequest {
        model: "gpt-5.2".to_string(),
        messages: vec![Message::text(MessageRole::User, "Return JSON.")],
        options: ChatRequestOptions {
            temperature: Some(0.1),
            max_tokens: Some(64),
            max_tokens_details: None,
            max_completion_tokens: Some(96),
            stream: Some(false),
            top_p: Some(0.9),
            stop: vec!["END".to_string(), "DONE".to_string()],
            response_format: Some(serde_json::json!({"type": "json_object"})),
            stream_options: Some(serde_json::json!({"include_usage": true})),
            audio: Some(serde_json::json!({"voice": "alloy", "format": "mp3"})),
            frequency_penalty: Some(0.2),
            logit_bias: Some(serde_json::json!({"42": -5})),
            logprobs: Some(true),
            metadata: Some(serde_json::json!({"trace_id": "trace-1"})),
            modalities: Some(serde_json::json!(["text"])),
            n: Some(2),
            parallel_tool_calls: Some(false),
            prediction: Some(serde_json::json!({"type": "content", "content": "done"})),
            presence_penalty: Some(0.3),
            reasoning_effort: Some("medium".to_string()),
            thinking: Some(serde_json::json!({"type": "disabled"})),
            seed: Some(1234),
            service_tier: Some("default".to_string()),
            store: Some(false),
            top_logprobs: Some(3),
            user: Some("user-1".to_string()),
            extensions: Default::default(),
        },
        tools: Vec::new(),
        tool_choice: None,
        extra_body: serde_json::Value::Null,
        extensions: Default::default(),
    };

    let json = client.to_openai_json(&request).unwrap();

    assert_eq!(json["model"], "gpt-5.2");
    assert!((json["temperature"].as_f64().unwrap() - 0.1).abs() < 0.000_001);
    assert!(json.get("max_tokens").is_none());
    assert_eq!(json["max_completion_tokens"], 96);
    assert!((json["top_p"].as_f64().unwrap() - 0.9).abs() < 0.000_001);
    assert_eq!(json["stop"], serde_json::json!(["END", "DONE"]));
    assert_eq!(
        json["response_format"],
        serde_json::json!({"type": "json_object"})
    );
    assert_eq!(
        json["stream_options"],
        serde_json::json!({"include_usage": true})
    );
    assert_eq!(
        json["audio"],
        serde_json::json!({"voice": "alloy", "format": "mp3"})
    );
    assert!((json["frequency_penalty"].as_f64().unwrap() - 0.2).abs() < 0.000_001);
    assert_eq!(json["logit_bias"], serde_json::json!({"42": -5}));
    assert_eq!(json["logprobs"], true);
    assert_eq!(json["metadata"], serde_json::json!({"trace_id": "trace-1"}));
    assert_eq!(json["modalities"], serde_json::json!(["text"]));
    assert_eq!(json["n"], 2);
    assert_eq!(json["parallel_tool_calls"], false);
    assert_eq!(
        json["prediction"],
        serde_json::json!({"type": "content", "content": "done"})
    );
    assert!((json["presence_penalty"].as_f64().unwrap() - 0.3).abs() < 0.000_001);
    assert_eq!(json["reasoning_effort"], "medium");
    assert_eq!(json["thinking"], serde_json::json!({"type": "disabled"}));
    assert_eq!(json["seed"], 1234);
    assert_eq!(json["service_tier"], "default");
    assert_eq!(json["store"], false);
    assert_eq!(json["top_logprobs"], 3);
    assert_eq!(json["user"], "user-1");
}

#[test]
fn openai_compatible_adapter_preserves_reasoning_extra_content_and_extra_body() {
    let client =
        OpenAiCompatibleChatClient::new("fallback-model", "https://api.openai.com/v1", "sk-test");
    let request = ChatRequest {
        model: "deepseek-v4-pro".to_string(),
        messages: vec![Message {
            role: MessageRole::Assistant,
            content: Vec::new(),
            name: None,
            tool_call_id: None,
            tool_calls: vec![ToolCall {
                id: "call_1".to_string(),
                name: "default_api:list_files".to_string(),
                arguments: r#"{"path":"."}"#.to_string(),
                index: None,
                extra_content: Some(serde_json::json!({
                    "google": {"thought_signature": "sig_123"}
                })),
                extensions: Default::default(),
            }],
            reasoning_content: Some("old-thought".to_string()),
            extensions: Default::default(),
        }],
        options: Default::default(),
        tools: Vec::new(),
        tool_choice: None,
        extra_body: serde_json::json!({
            "extra_body": {
                "google": {
                    "thinking_config": {
                        "thinkingLevel": "high",
                        "include_thoughts": true
                    }
                }
            }
        }),
        extensions: Default::default(),
    };

    let json = client.to_openai_json(&request).unwrap();

    assert_eq!(json["messages"][0]["role"], "assistant");
    assert!(json["messages"][0].get("content").is_none());
    assert_eq!(json["messages"][0]["reasoning_content"], "old-thought");
    assert_eq!(
        json["messages"][0]["tool_calls"][0]["extra_content"]["google"]["thought_signature"],
        "sig_123"
    );
    assert_eq!(
        json["extra_body"]["google"]["thinking_config"]["thinkingLevel"],
        "high"
    );
    assert_eq!(
        json["extra_body"]["google"]["thinking_config"]["include_thoughts"],
        true
    );
}

#[test]
fn openai_compatible_adapter_preserves_empty_reasoning_content() {
    let client =
        OpenAiCompatibleChatClient::new("fallback-model", "https://api.openai.com/v1", "sk-test");
    let request = ChatRequest {
        model: "deepseek-v4-pro".to_string(),
        messages: vec![Message {
            role: MessageRole::Assistant,
            content: Vec::new(),
            name: None,
            tool_call_id: None,
            tool_calls: Vec::new(),
            reasoning_content: Some(String::new()),
            extensions: Default::default(),
        }],
        options: Default::default(),
        tools: Vec::new(),
        tool_choice: None,
        extra_body: serde_json::Value::Null,
        extensions: Default::default(),
    };

    let json = client.to_openai_json(&request).unwrap();

    assert_eq!(json["messages"][0]["role"], "assistant");
    assert_eq!(
        json["messages"][0].get("content"),
        Some(&serde_json::json!(""))
    );
    assert_eq!(json["messages"][0]["reasoning_content"], "");
}

#[test]
fn openai_completion_json_preserves_reasoning_and_tool_call_extra_content() {
    let response = serde_json::json!({
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "model": "gemini-3-pro",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "done",
                "reasoning_content": "hidden",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": "{\"q\":\"a\"}"},
                    "extra_content": {
                        "google": {"thought_signature": "sig_123"}
                    }
                }]
            },
            "finish_reason": "stop"
        }]
    });

    let normalized = OpenAiCompatibleChatClient::normalize_completion_json(response).unwrap();

    assert_eq!(normalized.content, "done");
    assert_eq!(normalized.reasoning_content.as_deref(), Some("hidden"));
    assert_eq!(normalized.tool_calls[0].name, "lookup");
    assert_eq!(
        normalized.tool_calls[0]
            .extra_content
            .as_ref()
            .expect("extra content")["google"]["thought_signature"],
        "sig_123"
    );
}

#[test]
fn anthropic_adapter_extracts_system_prompt_and_user_messages() {
    let client =
        AnthropicChatClient::new("claude-sonnet-4-6", "https://api.anthropic.com", "sk-test");
    let request = ChatRequest {
        model: "claude-sonnet-4-6".to_string(),
        messages: vec![
            Message::text(MessageRole::System, "system one"),
            Message::text(MessageRole::System, "system two"),
            Message::text(MessageRole::User, "hello"),
            Message::text(MessageRole::Assistant, "hi"),
        ],
        options: ChatRequestOptions {
            temperature: Some(0.5),
            max_tokens: Some(128),
            stream: Some(false),
            ..Default::default()
        },
        tools: Vec::new(),
        tool_choice: None,
        extra_body: serde_json::Value::Null,
        extensions: Default::default(),
    };

    let json = client.to_anthropic_json(&request).unwrap();

    assert_eq!(json["model"], "claude-sonnet-4-6");
    assert_eq!(json["system"], "system one\nsystem two");
    assert_eq!(json["messages"][0]["role"], "user");
    assert_eq!(json["messages"][0]["content"][0]["text"], "hello");
    assert_eq!(json["messages"][1]["role"], "assistant");
    assert_eq!(json["max_tokens"], 128);
    assert_eq!(json["temperature"], 0.5);
}

#[test]
fn anthropic_adapter_maps_python_style_chat_options() {
    let client =
        AnthropicChatClient::new("claude-sonnet-4-6", "https://api.anthropic.com", "sk-test");
    let request = ChatRequest {
        model: "claude-sonnet-4-6".to_string(),
        messages: vec![Message::text(MessageRole::User, "hello")],
        options: ChatRequestOptions {
            max_tokens: Some(128),
            top_p: Some(0.8),
            stop: vec!["END".to_string(), "DONE".to_string()],
            thinking: Some(serde_json::json!({"type": "enabled", "budget_tokens": 16000})),
            ..Default::default()
        },
        tools: Vec::new(),
        tool_choice: None,
        extra_body: serde_json::Value::Null,
        extensions: Default::default(),
    };

    let json = client.to_anthropic_json(&request).unwrap();

    assert!((json["top_p"].as_f64().unwrap() - 0.8).abs() < 0.000_001);
    assert_eq!(json["stop_sequences"], serde_json::json!(["END", "DONE"]));
    assert_eq!(
        json["thinking"],
        serde_json::json!({"type": "enabled", "budget_tokens": 16000})
    );
}

#[test]
fn anthropic_adapter_maps_image_content_for_native_multimodal_models() {
    let client =
        AnthropicChatClient::new("claude-sonnet-4-6", "https://api.anthropic.com", "sk-test");
    let request = ChatRequest {
        model: "claude-sonnet-4-6".to_string(),
        messages: vec![Message {
            role: MessageRole::User,
            content: vec![
                MessageContent::text("describe this image"),
                MessageContent::ImageUrl {
                    url: "data:image/png;base64,AAAA".to_string(),
                    detail: None,
                    cache_control: None,
                    extensions: Default::default(),
                    nested_extensions: Default::default(),
                    nested_image: false,
                },
            ],
            name: None,
            tool_call_id: None,
            tool_calls: Vec::new(),
            reasoning_content: None,
            extensions: Default::default(),
        }],
        options: ChatRequestOptions {
            max_tokens: Some(128),
            ..Default::default()
        },
        tools: Vec::new(),
        tool_choice: None,
        extra_body: serde_json::Value::Null,
        extensions: Default::default(),
    };

    let json = client.to_anthropic_json(&request).unwrap();

    assert_eq!(json["messages"][0]["content"][0]["type"], "text");
    assert_eq!(json["messages"][0]["content"][1]["type"], "image");
    assert_eq!(
        json["messages"][0]["content"][1]["source"]["media_type"],
        "image/png"
    );
    assert_eq!(json["messages"][0]["content"][1]["source"]["data"], "AAAA");
}

#[test]
fn anthropic_adapter_maps_tools_and_multi_turn_tool_messages() {
    let client =
        AnthropicChatClient::new("claude-sonnet-4-6", "https://api.anthropic.com", "sk-test");
    let request = ChatRequest {
        model: "claude-sonnet-4-6".to_string(),
        messages: vec![
            Message::text(MessageRole::User, "What is the weather?"),
            Message {
                role: MessageRole::Assistant,
                content: Vec::new(),
                name: None,
                tool_call_id: None,
                tool_calls: vec![ToolCall::function(
                    "toolu_1",
                    "get_current_weather",
                    r#"{"location":"New York"}"#,
                )],
                reasoning_content: None,
                extensions: Default::default(),
            },
            Message {
                role: MessageRole::Tool,
                content: vec![MessageContent::text("72F and sunny")],
                name: None,
                tool_call_id: Some("toolu_1".to_string()),
                tool_calls: Vec::new(),
                reasoning_content: None,
                extensions: Default::default(),
            },
        ],
        options: ChatRequestOptions {
            max_tokens: Some(128),
            ..Default::default()
        },
        tools: vec![ChatTool::function(
            "get_current_weather",
            "Get the current weather in a given location",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "location": {"type": "string"}
                },
                "required": ["location"]
            }),
        )],
        tool_choice: Some("auto".into()),
        extra_body: serde_json::Value::Null,
        extensions: Default::default(),
    };

    let json = client.to_anthropic_json(&request).unwrap();

    assert_eq!(json["tools"][0]["name"], "get_current_weather");
    assert_eq!(json["tool_choice"]["type"], "auto");
    assert_eq!(json["messages"][1]["content"][0]["type"], "tool_use");
    assert_eq!(json["messages"][1]["content"][0]["id"], "toolu_1");
    assert_eq!(
        json["messages"][1]["content"][0]["input"]["location"],
        "New York"
    );
    assert_eq!(json["messages"][2]["role"], "user");
    assert_eq!(json["messages"][2]["content"][0]["type"], "tool_result");
    assert_eq!(json["messages"][2]["content"][0]["tool_use_id"], "toolu_1");
}

#[test]
fn anthropic_adapter_preserves_cache_control_extensions() {
    let client =
        AnthropicChatClient::new("claude-sonnet-4-6", "https://api.anthropic.com", "sk-test");
    let request = ChatRequest {
        model: "claude-sonnet-4-6".to_string(),
        messages: vec![
            Message {
                role: MessageRole::System,
                content: vec![MessageContent::Text {
                    text: "stable system block".to_string(),
                    cache_control: Some(serde_json::json!({"type": "ephemeral"})),
                    extensions: Default::default(),
                }],
                name: None,
                tool_call_id: None,
                tool_calls: Vec::new(),
                reasoning_content: None,
                extensions: Default::default(),
            },
            Message {
                role: MessageRole::User,
                content: vec![MessageContent::text("hello")],
                name: None,
                tool_call_id: None,
                tool_calls: Vec::new(),
                reasoning_content: None,
                extensions: Default::default(),
            },
        ],
        options: ChatRequestOptions {
            max_tokens: Some(128),
            ..Default::default()
        },
        tools: vec![ChatTool {
            name: "stable_tool".to_string(),
            description: Some("Stable tool schema".to_string()),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "value": {"type": "string"}
                }
            }),
            cache_control: Some(serde_json::json!({"type": "ephemeral"})),
            extensions: Default::default(),
        }],
        tool_choice: None,
        extra_body: serde_json::Value::Null,
        extensions: Default::default(),
    };

    let json = client.to_anthropic_json(&request).unwrap();

    assert_eq!(
        json["system"][0]["cache_control"],
        serde_json::json!({"type": "ephemeral"})
    );
    assert_eq!(
        json["tools"][0]["cache_control"],
        serde_json::json!({"type": "ephemeral"})
    );
}

#[test]
fn openai_adapter_maps_image_content_for_vision_models() {
    let client =
        OpenAiCompatibleChatClient::new("qwen3-vl-flash", "https://example.com/v1", "sk-test");
    let request = ChatRequest {
        model: "qwen3-vl-flash".to_string(),
        messages: vec![Message {
            role: MessageRole::User,
            content: vec![
                MessageContent::text("describe this image"),
                MessageContent::ImageUrl {
                    url: "data:image/png;base64,AAAA".to_string(),
                    detail: None,
                    cache_control: None,
                    extensions: Default::default(),
                    nested_extensions: Default::default(),
                    nested_image: false,
                },
            ],
            name: None,
            tool_call_id: None,
            tool_calls: Vec::new(),
            reasoning_content: None,
            extensions: Default::default(),
        }],
        options: Default::default(),
        tools: Vec::new(),
        tool_choice: None,
        extra_body: serde_json::Value::Null,
        extensions: Default::default(),
    };

    let json = client.to_openai_json(&request).unwrap();

    assert_eq!(json["messages"][0]["content"][0]["type"], "text");
    assert_eq!(json["messages"][0]["content"][1]["type"], "image_url");
    assert_eq!(
        json["messages"][0]["content"][1]["image_url"]["url"],
        "data:image/png;base64,AAAA"
    );
}

#[test]
fn openai_adapter_maps_tools_and_tool_choice() {
    let client =
        OpenAiCompatibleChatClient::new("deepseek-chat", "https://example.com/v1", "sk-test");
    let request = ChatRequest {
        model: "deepseek-chat".to_string(),
        messages: vec![Message::text(
            MessageRole::User,
            "What is the weather in New York?",
        )],
        options: Default::default(),
        tools: vec![ChatTool::function(
            "get_current_weather",
            "Get the current weather in a given location",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "location": {"type": "string"}
                },
                "required": ["location"]
            }),
        )],
        tool_choice: Some("auto".into()),
        extra_body: serde_json::Value::Null,
        extensions: Default::default(),
    };

    let json = client.to_openai_json(&request).unwrap();

    assert_eq!(json["tools"][0]["type"], "function");
    assert_eq!(json["tools"][0]["function"]["name"], "get_current_weather");
    assert_eq!(json["tool_choice"], "auto");
}

#[test]
fn openai_adapter_maps_multi_turn_tool_messages() {
    let client =
        OpenAiCompatibleChatClient::new("deepseek-chat", "https://example.com/v1", "sk-test");
    let request = ChatRequest {
        model: "deepseek-chat".to_string(),
        messages: vec![
            Message::text(MessageRole::User, "What is the weather?"),
            Message {
                role: MessageRole::Assistant,
                content: Vec::new(),
                name: None,
                tool_call_id: None,
                tool_calls: vec![ToolCall::function(
                    "call_1",
                    "get_current_weather",
                    r#"{"location":"New York"}"#,
                )],
                reasoning_content: None,
                extensions: Default::default(),
            },
            Message {
                role: MessageRole::Tool,
                content: vec![MessageContent::text("72F and sunny")],
                name: None,
                tool_call_id: Some("call_1".to_string()),
                tool_calls: Vec::new(),
                reasoning_content: None,
                extensions: Default::default(),
            },
        ],
        options: Default::default(),
        tools: Vec::new(),
        tool_choice: None,
        extra_body: serde_json::Value::Null,
        extensions: Default::default(),
    };

    let json = client.to_openai_json(&request).unwrap();

    assert_eq!(json["messages"][1]["role"], "assistant");
    assert_eq!(json["messages"][1]["tool_calls"][0]["id"], "call_1");
    assert_eq!(
        json["messages"][1]["tool_calls"][0]["function"]["name"],
        "get_current_weather"
    );
    assert_eq!(json["messages"][2]["role"], "tool");
    assert_eq!(json["messages"][2]["tool_call_id"], "call_1");
}

#[test]
fn openai_stream_chunk_json_normalizes_content_tools_and_usage() {
    let chunk = serde_json::json!({
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "gpt-4o",
        "choices": [{
            "index": 0,
            "delta": {
                "content": "hel",
                "tool_calls": [{
                    "index": 0,
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": "{\"q\""}
                }]
            },
            "finish_reason": null
        }],
        "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7}
    });

    let delta = OpenAiCompatibleChatClient::normalize_stream_chunk_json(chunk).unwrap();

    assert_eq!(delta.content, "hel");
    assert_eq!(delta.tool_calls[0].id, "call_1");
    assert_eq!(delta.tool_calls[0].name, "lookup");
    assert_eq!(delta.tool_calls[0].arguments, "{\"q\"");
    assert_eq!(delta.tool_calls[0].index, Some(0));
    let usage = delta.usage.unwrap();
    assert_eq!(usage.prompt_tokens, Some(3));
    assert_eq!(usage.completion_tokens, Some(4));
    assert_eq!(usage.total_tokens, Some(7));
}

#[test]
fn openai_completion_usage_distinguishes_missing_zero_positive_and_invalid_cache_values() {
    for (case, raw_usage, expected_read, expected_creation) in openai_cache_usage_cases() {
        let response = serde_json::json!({
            "id": format!("chatcmpl-{case}"),
            "object": "chat.completion",
            "created": 0,
            "model": "provider-model",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop"
            }],
            "usage": raw_usage.clone()
        });

        let normalized = OpenAiCompatibleChatClient::normalize_completion_json(response).unwrap();
        let usage = normalized.usage.expect(case);

        assert_eq!(usage.prompt_tokens, Some(11), "{case}");
        assert_eq!(usage.completion_tokens, Some(7), "{case}");
        assert_eq!(usage.input_tokens, Some(11), "{case}");
        assert_eq!(usage.output_tokens, Some(7), "{case}");
        assert_eq!(usage.cache_read_input_tokens, expected_read, "{case}");
        assert_eq!(
            usage.cache_creation_input_tokens, expected_creation,
            "{case}"
        );
        assert_eq!(usage.raw_usage, Some(raw_usage), "{case}");
    }
}

#[test]
fn openai_stream_usage_distinguishes_missing_zero_positive_and_invalid_cache_values() {
    for (case, raw_usage, expected_read, expected_creation) in openai_cache_usage_cases() {
        let chunk = serde_json::json!({
            "id": format!("chatcmpl-{case}"),
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "provider-model",
            "choices": [],
            "usage": raw_usage.clone()
        });

        let delta = OpenAiCompatibleChatClient::normalize_stream_chunk_json(chunk).unwrap();
        let usage = delta.usage.expect(case);

        assert!(!delta.done, "{case}");
        assert_eq!(usage.prompt_tokens, Some(11), "{case}");
        assert_eq!(usage.completion_tokens, Some(7), "{case}");
        assert_eq!(usage.input_tokens, Some(11), "{case}");
        assert_eq!(usage.output_tokens, Some(7), "{case}");
        assert_eq!(usage.cache_read_input_tokens, expected_read, "{case}");
        assert_eq!(
            usage.cache_creation_input_tokens, expected_creation,
            "{case}"
        );
        assert_eq!(usage.raw_usage, Some(raw_usage), "{case}");
    }
}

fn openai_cache_usage_cases() -> Vec<(&'static str, serde_json::Value, Option<u32>, Option<u32>)> {
    vec![
        (
            "missing",
            serde_json::json!({
                "prompt_tokens": 11,
                "completion_tokens": 7,
                "total_tokens": 18
            }),
            None,
            None,
        ),
        (
            "nested-explicit-zero",
            serde_json::json!({
                "prompt_tokens": 11,
                "completion_tokens": 7,
                "total_tokens": 18,
                "prompt_tokens_details": {"cached_tokens": 0},
                "input_tokens_details": {"cache_creation_tokens": 0}
            }),
            Some(0),
            Some(0),
        ),
        (
            "top-level-explicit-zero",
            serde_json::json!({
                "prompt_tokens": 11,
                "completion_tokens": 7,
                "total_tokens": 18,
                "cached_tokens": 0
            }),
            Some(0),
            None,
        ),
        (
            "nested-positive",
            serde_json::json!({
                "prompt_tokens": 11,
                "completion_tokens": 7,
                "total_tokens": 18,
                "input_tokens_details": {
                    "cached_tokens": 6,
                    "cache_creation_tokens": 4
                }
            }),
            Some(6),
            Some(4),
        ),
        (
            "top-level-positive",
            serde_json::json!({
                "prompt_tokens": 11,
                "completion_tokens": 7,
                "total_tokens": 18,
                "cached_tokens": 6
            }),
            Some(6),
            None,
        ),
        (
            "invalid",
            serde_json::json!({
                "prompt_tokens": 11,
                "completion_tokens": 7,
                "total_tokens": 18,
                "cached_tokens": "6",
                "prompt_tokens_details": {"cached_tokens": null},
                "input_tokens_details": {"cache_creation_tokens": 4.5}
            }),
            None,
            None,
        ),
    ]
}

#[test]
fn openai_stream_chunk_json_preserves_tool_call_index() {
    let chunk = serde_json::json!({
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "gpt-4o",
        "choices": [{
            "index": 0,
            "delta": {
                "tool_calls": [{
                    "index": 2,
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": "{\"q\""}
                }]
            },
            "finish_reason": null
        }]
    });

    let delta = OpenAiCompatibleChatClient::normalize_stream_chunk_json(chunk).unwrap();

    assert_eq!(delta.tool_calls[0].index, Some(2));
}

#[test]
fn openai_stream_chunks_preserve_interleaved_idless_tool_indices() {
    for index in [0, 7, 0, 7] {
        let chunk = serde_json::json!({
            "id": "chatcmpl-interleaved", "object": "chat.completion.chunk",
            "created": 0, "model": "gpt-4o",
            "choices": [{"index": 0, "delta": {"tool_calls": [{
                "index": index, "function": {"arguments": "fragment"}
            }]}, "finish_reason": null}]
        });
        let delta = OpenAiCompatibleChatClient::normalize_stream_chunk_json(chunk).unwrap();
        assert_eq!(delta.tool_calls.len(), 1);
        assert_eq!(delta.tool_calls[0].index, Some(index));
        assert_eq!(delta.tool_calls[0].id, "");
        assert_eq!(delta.tool_calls[0].name, "");
        assert_eq!(delta.tool_calls[0].arguments, "fragment");
    }
}

#[test]
fn openai_stream_chunk_json_preserves_tool_call_extra_content() {
    let chunk = serde_json::json!({
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "gemini-3-pro",
        "choices": [{
            "index": 0,
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": "{\"q\""},
                    "extra_content": {
                        "google": {"thought_signature": "sig_123"}
                    }
                }]
            },
            "finish_reason": null
        }]
    });

    let delta = OpenAiCompatibleChatClient::normalize_stream_chunk_json(chunk).unwrap();

    assert_eq!(delta.tool_calls[0].id, "call_1");
    assert_eq!(
        delta.tool_calls[0]
            .extra_content
            .as_ref()
            .expect("extra content")["google"]["thought_signature"],
        "sig_123"
    );
}

#[test]
fn openai_stream_chunk_json_extracts_reasoning_tags() {
    let chunk = serde_json::json!({
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "deepseek-chat",
        "choices": [{
            "index": 0,
            "delta": {"content": "answer <think>hidden reasoning</think> final"},
            "finish_reason": null
        }]
    });

    let delta = OpenAiCompatibleChatClient::normalize_stream_chunk_json(chunk).unwrap();

    assert_eq!(delta.content, "answer  final");
    assert_eq!(delta.reasoning_content, "hidden reasoning");
}

#[test]
fn openai_stream_chunk_json_preserves_reasoning_content_field() {
    let chunk = serde_json::json!({
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "deepseek-v4-pro",
        "choices": [{
            "index": 0,
            "delta": {"reasoning_content": "step-1"},
            "finish_reason": null
        }]
    });

    let delta = OpenAiCompatibleChatClient::normalize_stream_chunk_json(chunk).unwrap();

    assert_eq!(delta.reasoning_content, "step-1");
}

#[test]
fn gemini_stream_chunk_json_extracts_thought_tags() {
    let chunk = serde_json::json!({
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "gemini-3-pro",
        "choices": [{
            "index": 0,
            "delta": {"content": "<thought>hidden</thought>visible"},
            "finish_reason": null
        }]
    });

    let delta = OpenAiCompatibleChatClient::normalize_stream_chunk_json(chunk).unwrap();

    assert_eq!(delta.content, "visible");
    assert_eq!(delta.reasoning_content, "hidden");
}

#[tokio::test]
async fn openai_compatible_completion_sends_empty_content_for_reasoning_only_message() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let api_base = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let request = read_http_request(&mut socket).await;
        let body = request.split("\r\n\r\n").nth(1).expect("request body");
        let json: serde_json::Value = serde_json::from_str(body).unwrap();

        assert!(request.starts_with("POST /chat/completions "));
        assert_eq!(json["messages"][0]["role"], "assistant");
        assert_eq!(
            json["messages"][0].get("content"),
            Some(&serde_json::json!(""))
        );
        assert_eq!(json["messages"][0]["reasoning_content"], "hidden reasoning");

        let response = serde_json::json!({
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 0,
            "model": "deepseek-v4-pro",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        })
        .to_string();
        let response = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n{}",
            response.len(),
            response
        );
        use tokio::io::AsyncWriteExt;
        socket.write_all(response.as_bytes()).await.unwrap();
    });

    let client = OpenAiCompatibleChatClient::new("fallback-model", api_base, "sk-test");
    let response = client
        .create_completion(ChatRequest {
            model: "deepseek-v4-pro".to_string(),
            messages: vec![Message {
                role: MessageRole::Assistant,
                content: Vec::new(),
                name: None,
                tool_call_id: None,
                tool_calls: Vec::new(),
                reasoning_content: Some("hidden reasoning".to_string()),
                extensions: Default::default(),
            }],
            options: Default::default(),
            tools: Vec::new(),
            tool_choice: None,
            extra_body: serde_json::Value::Null,
            extensions: Default::default(),
        })
        .await
        .unwrap();
    server.await.unwrap();

    assert_eq!(response.content, "ok");
}

#[tokio::test]
async fn openai_compatible_completion_preserves_usage_on_typed_request_path() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let api_base = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let request = read_http_request(&mut socket).await;
        let body = request.split("\r\n\r\n").nth(1).expect("request body");
        let json: serde_json::Value = serde_json::from_str(body).unwrap();

        assert!(request.starts_with("POST /chat/completions "));
        assert_eq!(json["model"], "provider-model");
        assert_eq!(json["messages"][0]["content"], "hello");
        assert!(json.get("stream").is_none());
        assert!(json.get("stream_options").is_none());

        let response = serde_json::json!({
            "id": "chatcmpl-usage",
            "object": "chat.completion",
            "created": 0,
            "model": "provider-model",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 11,
                "completion_tokens": 7,
                "total_tokens": 18,
                "cache_read_input_tokens": 6,
                "cache_creation_input_tokens": 4
            }
        })
        .to_string();
        let response = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n{}",
            response.len(),
            response
        );
        use tokio::io::AsyncWriteExt;
        socket.write_all(response.as_bytes()).await.unwrap();
    });

    let client = OpenAiCompatibleChatClient::new("provider-model", api_base, "sk-test");
    let response = client
        .create_completion(ChatRequest::new(
            "provider-model",
            vec![Message::text(MessageRole::User, "hello")],
        ))
        .await
        .unwrap();
    server.await.unwrap();
    let usage = response.usage.unwrap();

    assert_eq!(usage.cache_read_input_tokens, Some(6));
    assert_eq!(usage.cache_creation_input_tokens, Some(4));
    assert_eq!(
        usage.raw_usage.unwrap()["cache_read_input_tokens"],
        serde_json::json!(6)
    );
}

#[tokio::test]
async fn openai_compatible_stream_requests_and_preserves_provider_usage() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let api_base = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let request = read_http_request(&mut socket).await;
        let body = request.split("\r\n\r\n").nth(1).expect("request body");
        let json: serde_json::Value = serde_json::from_str(body).unwrap();

        assert!(request.starts_with("POST /chat/completions "));
        assert_eq!(json["model"], "provider-model");
        assert_eq!(json["stream"], true);
        assert_eq!(
            json["stream_options"],
            serde_json::json!({"include_usage": true})
        );

        let finish_chunk = serde_json::json!({
            "id": "chatcmpl-stream-finish",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "provider-model",
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": "stop"
            }],
            "usage": null
        });
        let usage_chunk = serde_json::json!({
            "id": "chatcmpl-stream-usage",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "provider-model",
            "choices": [],
            "usage": {
                "prompt_tokens": 11,
                "completion_tokens": 7,
                "total_tokens": 18,
                "prompt_tokens_details": {"cached_tokens": 6}
            }
        });
        let body = format!("data: {finish_chunk}\n\ndata: {usage_chunk}\n\ndata: [DONE]\n\n");
        let response = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        use tokio::io::AsyncWriteExt;
        socket.write_all(response.as_bytes()).await.unwrap();
    });

    let client = OpenAiCompatibleChatClient::new("provider-model", api_base, "sk-test");
    let request = ChatRequest::new(
        "provider-model",
        vec![Message::text(MessageRole::User, "hello")],
    );
    let mut stream = client.create_stream(request).await.unwrap();
    let finish_delta = stream.next().await.unwrap().unwrap();
    let usage_delta = stream.next().await.unwrap().unwrap();
    server.await.unwrap();
    let usage = usage_delta.usage.unwrap();

    assert!(finish_delta.done);
    assert!(!usage_delta.done);
    assert_eq!(usage.prompt_tokens, Some(11));
    assert_eq!(usage.completion_tokens, Some(7));
    assert_eq!(usage.total_tokens, Some(18));
    assert_eq!(usage.cache_read_input_tokens, Some(6));
    assert_eq!(
        usage.raw_usage.unwrap()["prompt_tokens_details"]["cached_tokens"],
        serde_json::json!(6)
    );
}

#[tokio::test]
async fn generic_openai_completion_producers_preserve_omitted_cache_usage() {
    for producer in ["direct-new", "openai-factory"] {
        let raw_usage = serde_json::json!({
            "prompt_tokens": 11,
            "completion_tokens": 7,
            "total_tokens": 18
        });
        let (api_base, server) = spawn_openai_completion_server(raw_usage.clone()).await;
        let client: Box<dyn ChatClient> = match producer {
            "direct-new" => Box::new(OpenAiCompatibleChatClient::new(
                "provider-model",
                api_base,
                "sk-test",
            )),
            "openai-factory" => {
                create_chat_client(BackendType::OpenAI, "provider-model", api_base, "sk-test")
            }
            _ => unreachable!(),
        };

        let response = client
            .create_completion(ChatRequest::new(
                "provider-model",
                vec![Message::text(MessageRole::User, "hello")],
            ))
            .await
            .unwrap();
        server.await.unwrap();
        let usage = response.usage.expect(producer);

        assert_eq!(usage.cache_read_input_tokens, None, "{producer}");
        assert_eq!(usage.raw_usage, Some(raw_usage), "{producer}");
    }
}

#[tokio::test]
async fn moonshot_factory_completion_normalizes_only_omitted_cache_usage() {
    for (case, raw_usage, expected_cache_read) in moonshot_cache_read_cases() {
        let (api_base, server) = spawn_openai_completion_server(raw_usage.clone()).await;
        let client =
            create_chat_client(BackendType::Moonshot, "provider-model", api_base, "sk-test");

        let response = client
            .create_completion(ChatRequest::new(
                "provider-model",
                vec![Message::text(MessageRole::User, "hello")],
            ))
            .await
            .unwrap();
        server.await.unwrap();
        let usage = response.usage.expect(case);

        assert_eq!(usage.cache_read_input_tokens, expected_cache_read, "{case}");
        assert_eq!(usage.raw_usage, Some(raw_usage), "{case}");
    }
}

#[tokio::test]
async fn moonshot_factory_stream_normalizes_only_omitted_cache_usage() {
    for (case, raw_usage, expected_cache_read) in moonshot_cache_read_cases() {
        let (api_base, server) = spawn_openai_stream_server(raw_usage.clone()).await;
        let client =
            create_chat_client(BackendType::Moonshot, "provider-model", api_base, "sk-test");
        let mut stream = client
            .create_stream(ChatRequest::new(
                "provider-model",
                vec![Message::text(MessageRole::User, "hello")],
            ))
            .await
            .unwrap();

        let delta = stream.next().await.unwrap().unwrap();
        assert!(stream.next().await.is_none(), "{case}");
        server.await.unwrap();
        let usage = delta.usage.expect(case);

        assert_eq!(usage.cache_read_input_tokens, expected_cache_read, "{case}");
        assert_eq!(usage.raw_usage, Some(raw_usage), "{case}");
    }
}

fn moonshot_cache_read_cases() -> Vec<(&'static str, serde_json::Value, Option<u32>)> {
    vec![
        (
            "omitted",
            serde_json::json!({
                "prompt_tokens": 11,
                "completion_tokens": 7,
                "total_tokens": 18
            }),
            Some(0),
        ),
        (
            "invalid-top-level",
            serde_json::json!({
                "prompt_tokens": 11,
                "completion_tokens": 7,
                "total_tokens": 18,
                "cached_tokens": "6"
            }),
            None,
        ),
        (
            "null-nested",
            serde_json::json!({
                "prompt_tokens": 11,
                "completion_tokens": 7,
                "total_tokens": 18,
                "prompt_tokens_details": {"cached_tokens": null}
            }),
            None,
        ),
    ]
}

#[tokio::test]
async fn openai_compatible_stream_preserves_explicit_stream_options() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let api_base = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let request = read_http_request(&mut socket).await;
        let body = request.split("\r\n\r\n").nth(1).expect("request body");
        let json: serde_json::Value = serde_json::from_str(body).unwrap();

        assert!(request.starts_with("POST /chat/completions "));
        assert_eq!(json["stream"], true);
        assert_eq!(
            json["stream_options"],
            serde_json::json!({"include_usage": false})
        );

        let body = "data: [DONE]\n\n";
        let response = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        use tokio::io::AsyncWriteExt;
        socket.write_all(response.as_bytes()).await.unwrap();
    });

    let client = OpenAiCompatibleChatClient::new("provider-model", api_base, "sk-test");
    let mut request = ChatRequest::new(
        "provider-model",
        vec![Message::text(MessageRole::User, "hello")],
    );
    request.options.stream = Some(false);
    request.options.stream_options = Some(serde_json::json!({"include_usage": false}));
    let mut stream = client.create_stream(request).await.unwrap();

    assert!(stream.next().await.is_none());
    server.await.unwrap();
}

#[tokio::test]
async fn openai_compatible_completion_preserves_http_error_metadata() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let api_base = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let _request = read_http_request(&mut socket).await;
        let body = r#"{"error":{"message":"slow down","code":"rate_limit_exceeded"}}"#;
        let response = format!(
            "HTTP/1.1 429 Too Many Requests\r\ncontent-type: application/json\r\nretry-after-ms: 1500\r\nx-request-id: req-openai-429\r\ncontent-length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        use tokio::io::AsyncWriteExt;
        socket.write_all(response.as_bytes()).await.unwrap();
    });

    let client = OpenAiCompatibleChatClient::new("provider-model", api_base, "sk-test");
    let error = client
        .create_completion(ChatRequest::new(
            "provider-model",
            vec![Message::text(MessageRole::User, "hello")],
        ))
        .await
        .unwrap_err();
    server.await.unwrap();

    match error {
        vv_llm::VvLlmError::Classified(details) => {
            assert_eq!(details.kind, vv_llm::ErrorKind::RateLimited);
            assert_eq!(details.status_code, Some(429));
            assert_eq!(
                details.provider_code.as_deref(),
                Some("rate_limit_exceeded")
            );
            assert_eq!(details.retry_after_seconds, Some(1.5));
            assert_eq!(details.request_id.as_deref(), Some("req-openai-429"));
        }
        other => panic!("expected classified HTTP error, got {other:?}"),
    }
}

#[tokio::test]
async fn openai_compatible_stream_preserves_http_error_metadata() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let api_base = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let _request = read_http_request(&mut socket).await;
        let body = r#"{"error":{"message":"slow down","code":"rate_limit_exceeded"}}"#;
        let response = format!(
            "HTTP/1.1 429 Too Many Requests\r\ncontent-type: application/json\r\nretry-after: 2.25\r\nrequest-id: req-openai-stream-429\r\ncontent-length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        use tokio::io::AsyncWriteExt;
        socket.write_all(response.as_bytes()).await.unwrap();
    });

    let client = OpenAiCompatibleChatClient::new("provider-model", api_base, "sk-test");
    let error = match client
        .create_stream(ChatRequest::new(
            "provider-model",
            vec![Message::text(MessageRole::User, "hello")],
        ))
        .await
    {
        Ok(_) => panic!("expected rate-limit error"),
        Err(error) => error,
    };
    server.await.unwrap();

    match error {
        vv_llm::VvLlmError::Classified(details) => {
            assert_eq!(details.kind, vv_llm::ErrorKind::RateLimited);
            assert_eq!(details.status_code, Some(429));
            assert_eq!(
                details.provider_code.as_deref(),
                Some("rate_limit_exceeded")
            );
            assert_eq!(details.retry_after_seconds, Some(2.25));
            assert_eq!(details.request_id.as_deref(), Some("req-openai-stream-429"));
        }
        other => panic!("expected classified HTTP error, got {other:?}"),
    }
}

#[tokio::test]
async fn anthropic_direct_completion_uses_json_path_for_cache_control_and_tools() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let api_base = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let request = read_http_request(&mut socket).await;
        let body = request.split("\r\n\r\n").nth(1).expect("request body");
        let json: serde_json::Value = serde_json::from_str(body).unwrap();

        assert!(request.starts_with("POST /v1/messages "));
        assert_eq!(
            json["messages"][0]["content"][0]["cache_control"],
            serde_json::json!({"type": "ephemeral"})
        );
        assert_eq!(
            json["tools"][0]["cache_control"],
            serde_json::json!({"type": "ephemeral"})
        );
        assert_eq!(
            json["thinking"],
            serde_json::json!({"type": "enabled", "budget_tokens": 16000})
        );

        let response = serde_json::json!({
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-6",
            "content": [
                {"type": "text", "text": "ok"},
                {"type": "tool_use", "id": "toolu_1", "name": "stable_tool", "input": {"value": "seen"}}
            ],
            "stop_reason": "end_turn",
            "stop_sequence": null,
            "usage": {
                "input_tokens": 5,
                "output_tokens": 7,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 3
            }
        })
        .to_string();
        let response = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n{}",
            response.len(),
            response
        );
        use tokio::io::AsyncWriteExt;
        socket.write_all(response.as_bytes()).await.unwrap();
    });

    let client = AnthropicChatClient::new("claude-sonnet-4-6", api_base, "sk-test");
    let response = client
        .create_completion(ChatRequest {
            model: "claude-sonnet-4-6".to_string(),
            messages: vec![Message {
                role: MessageRole::User,
                content: vec![MessageContent::text_with_cache_control(
                    "stable prompt block",
                    serde_json::json!({"type": "ephemeral"}),
                )],
                name: None,
                tool_call_id: None,
                tool_calls: Vec::new(),
                reasoning_content: None,
                extensions: Default::default(),
            }],
            options: ChatRequestOptions {
                max_tokens: Some(128),
                thinking: Some(serde_json::json!({"type": "enabled", "budget_tokens": 16000})),
                ..Default::default()
            },
            tools: vec![ChatTool::function(
                "stable_tool",
                "Stable tool schema",
                serde_json::json!({"type": "object"}),
            )
            .with_cache_control(serde_json::json!({"type": "ephemeral"}))],
            tool_choice: None,
            extra_body: serde_json::Value::Null,
            extensions: Default::default(),
        })
        .await
        .unwrap();
    server.await.unwrap();

    assert_eq!(response.content, "ok");
    assert_eq!(response.tool_calls[0].name, "stable_tool");
    assert_eq!(response.tool_calls[0].arguments, r#"{"value":"seen"}"#);
    let usage = response.usage.unwrap();
    assert_eq!(usage.prompt_tokens, Some(5));
    assert_eq!(usage.completion_tokens, Some(7));
    assert_eq!(usage.total_tokens, Some(12));
    assert_eq!(usage.input_tokens, Some(5));
    assert_eq!(usage.output_tokens, Some(7));
    assert_eq!(usage.cache_read_input_tokens, Some(0));
    assert_eq!(usage.cache_creation_input_tokens, Some(3));
}

#[tokio::test]
async fn anthropic_direct_error_preserves_retry_after_hint() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let api_base = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let _request = read_http_request(&mut socket).await;
        let body = r#"{"type":"error","error":{"type":"rate_limit_error","message":"slow down"}}"#;
        let response = format!(
            "HTTP/1.1 429 Too Many Requests\r\ncontent-type: application/json\r\nretry-after-ms: 1500\r\ncontent-length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        use tokio::io::AsyncWriteExt;
        socket.write_all(response.as_bytes()).await.unwrap();
    });

    let client = AnthropicChatClient::new("claude-sonnet-4-6", api_base, "sk-test");
    let mut request = ChatRequest::new(
        "claude-sonnet-4-6",
        vec![Message::text(MessageRole::User, "hello")],
    );
    request.options.thinking = Some(serde_json::json!({"type": "disabled"}));
    let error = client.create_completion(request).await.unwrap_err();
    server.await.unwrap();

    assert_eq!(error.kind(), vv_llm::ErrorKind::RateLimited);
    assert_eq!(error.retry_after_seconds(), Some(1.5));
}

#[tokio::test]
async fn chat_client_trait_supports_stream_return_type() {
    struct StaticStreamClient;

    #[async_trait::async_trait]
    impl vv_llm::ChatClient for StaticStreamClient {
        fn provider_name(&self) -> &'static str {
            "static"
        }

        async fn create_completion(
            &self,
            _request: ChatRequest,
        ) -> Result<vv_llm::ChatResponse, vv_llm::VvLlmError> {
            unreachable!("stream test only")
        }

        async fn create_stream(
            &self,
            _request: ChatRequest,
        ) -> Result<vv_llm::ChatStream, vv_llm::VvLlmError> {
            Ok(Box::pin(futures_util::stream::iter([Ok(
                ChatStreamDelta {
                    content: "pong".to_string(),
                    ..Default::default()
                },
            )])))
        }
    }

    let client = StaticStreamClient;
    let mut stream = client
        .create_stream(ChatRequest::new(
            "unit",
            vec![Message::text(MessageRole::User, "ping")],
        ))
        .await
        .unwrap();
    let delta = stream.next().await.unwrap().unwrap();
    assert_eq!(delta.content, "pong");
}

async fn read_http_request(socket: &mut tokio::net::TcpStream) -> String {
    use tokio::io::AsyncReadExt;

    let mut buffer = Vec::new();
    let mut chunk = [0_u8; 1024];
    loop {
        let read = socket.read(&mut chunk).await.unwrap();
        if read == 0 {
            break;
        }
        buffer.extend_from_slice(&chunk[..read]);
        if http_request_is_complete(&buffer) {
            break;
        }
    }
    String::from_utf8(buffer).unwrap()
}

async fn spawn_openai_completion_server(
    raw_usage: serde_json::Value,
) -> (String, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let api_base = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let request = read_http_request(&mut socket).await;
        assert!(request.starts_with("POST /chat/completions "));

        let response = serde_json::json!({
            "id": "chatcmpl-cache-policy",
            "object": "chat.completion",
            "created": 0,
            "model": "provider-model",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop"
            }],
            "usage": raw_usage
        })
        .to_string();
        let response = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n{}",
            response.len(),
            response
        );
        use tokio::io::AsyncWriteExt;
        socket.write_all(response.as_bytes()).await.unwrap();
    });

    (api_base, server)
}

async fn spawn_openai_stream_server(
    raw_usage: serde_json::Value,
) -> (String, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let api_base = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let request = read_http_request(&mut socket).await;
        assert!(request.starts_with("POST /chat/completions "));

        let usage_chunk = serde_json::json!({
            "id": "chatcmpl-cache-policy-stream",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "provider-model",
            "choices": [],
            "usage": raw_usage
        });
        let body = format!("data: {usage_chunk}\n\ndata: [DONE]\n\n");
        let response = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        use tokio::io::AsyncWriteExt;
        socket.write_all(response.as_bytes()).await.unwrap();
    });

    (api_base, server)
}

fn http_request_is_complete(buffer: &[u8]) -> bool {
    let Some(header_end) = buffer.windows(4).position(|window| window == b"\r\n\r\n") else {
        return false;
    };
    let header = String::from_utf8_lossy(&buffer[..header_end]);
    let content_length = header
        .lines()
        .find_map(|line| line.strip_prefix("content-length:"))
        .or_else(|| {
            header
                .lines()
                .find_map(|line| line.strip_prefix("Content-Length:"))
        })
        .and_then(|value| value.trim().parse::<usize>().ok())
        .unwrap_or(0);
    buffer.len() >= header_end + 4 + content_length
}

#[tokio::test]
async fn vertex_token_provider_reuses_valid_cached_token() {
    let provider = GoogleAccessTokenProvider::new(serde_json::json!({
        "access_token": "cached-token",
        "access_token_expires_at": 4102444800.0
    }))
    .unwrap();

    let token = provider.access_token().await.unwrap();

    assert_eq!(token.token, "cached-token");
    assert_eq!(token.expires_at, 4102444800.0);
}

#[test]
fn output_limits_follow_the_selected_protocol_and_model() {
    let client = OpenAiCompatibleChatClient::new("gpt-5", "https://example.invalid", "");
    let mut request = ChatRequest::new(
        "gpt-5",
        vec![Message::text(MessageRole::User, "a".repeat(8192))],
    );
    let body = client.to_openai_json(&request).unwrap();
    assert!(body.get("max_tokens").is_none() && body.get("max_completion_tokens").is_none());
    assert_eq!(body["messages"][0]["content"], "a".repeat(8192));
    request.options.max_tokens = Some(43);
    for id in ["gpt-5", "openai/gpt-5"] {
        request.model = id.into();
        let body = client.to_openai_json(&request).unwrap();
        assert_eq!(body["max_completion_tokens"], 43);
        assert!(body.get("max_tokens").is_none());
    }
    request.model = "deepseek-v4-flash".into();
    assert_eq!(client.to_openai_json(&request).unwrap()["max_tokens"], 43);
    request.options.max_tokens = None;
    request.model = "claude-sonnet-4-6".into();
    let client = AnthropicChatClient::new("custom", "https://example.invalid", "");
    let expected = vv_llm::default_chat_backends()["anthropic"].models["claude-sonnet-4-6"]
        .max_output_tokens
        .unwrap();
    assert_eq!(
        client.to_anthropic_json(&request).unwrap()["max_tokens"],
        expected
    );
    request.model = "custom".into();
    assert!(client
        .to_anthropic_json(&request)
        .unwrap_err()
        .to_string()
        .contains("max_tokens"));
    let client = client.with_max_output_tokens(32);
    assert_eq!(
        client.to_anthropic_json(&request).unwrap()["max_tokens"],
        32
    );
    request.options.max_completion_tokens = Some(16);
    assert_eq!(
        client.to_anthropic_json(&request).unwrap()["max_tokens"],
        16
    );
}

#[tokio::test]
async fn anthropic_plain_messages_reuse_connection_and_preserve_context_errors() {
    use tokio::io::AsyncWriteExt;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        for (status, body) in [
            (
                "200 OK",
                r#"{"id":"m","model":"custom","content":[{"type":"text","text":"hello"}],"usage":{"input_tokens":8,"output_tokens":3,"cache_read_input_tokens":4}}"#,
            ),
            (
                "400 Bad Request",
                r#"{"error":{"type":"invalid_request_error","message":"context length exceeded"}}"#,
            ),
        ] {
            let raw = read_http_request(&mut socket).await;
            let data: serde_json::Value =
                serde_json::from_str(raw.split_once("\r\n\r\n").unwrap().1).unwrap();
            assert_eq!(data["max_tokens"], 80);
            assert_eq!(
                data["messages"][0]["content"][0]["text"],
                "long".repeat(500)
            );
            let response=format!("HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n{body}",body.len());
            socket.write_all(response.as_bytes()).await.unwrap();
        }
    });
    let settings=vv_llm::LlmSettings::from_json_str(&serde_json::json!({
        "endpoints":[{"id":"loop","api_base":base,"api_key":"test"}],
        "backends":{"anthropic":{"models":{"custom":{"id":"custom","endpoints":["loop"],"context_length":10,"max_output_tokens":80}}}}
    }).to_string()).unwrap();
    let client = create_chat_client_from_resolved(
        settings
            .resolve_chat_model(BackendType::Anthropic, "custom")
            .unwrap(),
    )
    .unwrap();
    let request = ChatRequest::new(
        "custom",
        vec![Message::text(MessageRole::User, "long".repeat(500))],
    );
    tokio::time::timeout(std::time::Duration::from_secs(8), async {
        let response = client.create_completion(request.clone()).await.unwrap();
        assert_eq!(response.usage.unwrap().cache_read_input_tokens, Some(4));
        let err = client.create_completion(request).await.unwrap_err();
        assert_eq!(err.kind(), vv_llm::ErrorKind::ContextLength);
        server.await.unwrap();
    })
    .await
    .unwrap();
}
