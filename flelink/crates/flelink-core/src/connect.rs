//! `flelink connect`: how coding agents and chat apps reach the model FLE Link serves. The engine (llama-server, also the
//! FLE build) answers three API shapes on the same address: OpenAI Chat Completions (`/v1/chat/completions`), OpenAI
//! Responses (`/v1/responses`) and Anthropic Messages (`/v1/messages`), so each tool gets the shape it speaks natively.
//! No key is checked on this machine; the tools that insist on one get a placeholder.
use std::time::Duration;

/// One tool: where its setting goes and the text to put there.
pub struct Snippet {
    pub id: &'static str,
    pub title: &'static str,
    /// a file, or "shell" for lines to run before starting the tool
    pub place: &'static str,
    pub text: String,
}

/// The tools FLE Link writes a setting for; `base` without a trailing slash and without `/v1`, `model` as the API names it.
pub fn snippets(base: &str, model: &str) -> Vec<Snippet> {
    snippets_with_key(base, model, None)
}

/// The same, for a server that asks for an API key (an engine on the network, see `plan::secure_listen`): every
/// setting carries `key`.
pub fn snippets_with_key(base: &str, model: &str, key: Option<&str>) -> Vec<Snippet> {
    let base = base.trim_end_matches('/').trim_end_matches("/v1");
    let token = key.unwrap_or("flelink");
    let codex_key = key
        .map(|k| format!("# export FLELINK_API_KEY={k}\n"))
        .unwrap_or_default();
    let codex_env = if key.is_some() {
        "\nenv_key = \"FLELINK_API_KEY\""
    } else {
        ""
    };
    let oc_key = key
        .map(|k| format!(", \"apiKey\": \"{k}\""))
        .unwrap_or_default();
    let api_key = key
        .map(|k| format!("{k} (as `Authorization: Bearer {k}`)"))
        .unwrap_or_else(|| "none needed (any text where an app insists)".into());
    // the Studio names a model by its title ("Llama 3.2 1B Instruct"): quoted for the shell, escaped for JSON and TOML
    let sh = if model
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || "._-:/".contains(c))
    {
        model.to_string()
    } else {
        format!("'{}'", model.replace('\'', "'\\''"))
    };
    let js = serde_json::to_string(model).unwrap_or_default();
    let js_inner = &js[1..js.len() - 1];
    let model = js_inner;
    vec![
        Snippet {
            id: "claude",
            title: "Claude Code",
            place: "shell",
            text: format!(
                "export ANTHROPIC_BASE_URL={base}\nexport ANTHROPIC_AUTH_TOKEN={token}\nexport ANTHROPIC_MODEL={sh}\n\
                 export ANTHROPIC_DEFAULT_HAIKU_MODEL={sh}\nclaude"
            ),
        },
        Snippet {
            id: "codex",
            title: "Codex CLI",
            place: "~/.codex/config.toml",
            text: format!(
                "{codex_key}model = \"{model}\"\nmodel_provider = \"flelink\"\n\n[model_providers.flelink]\nname = \"FLE Link\"\n\
                 base_url = \"{base}/v1\"\nwire_api = \"responses\"{codex_env}"
            ),
        },
        Snippet {
            id: "opencode",
            title: "OpenCode",
            place: "~/.config/opencode/opencode.json",
            text: format!(
                "{{\n  \"$schema\": \"https://opencode.ai/config.json\",\n  \"model\": \"flelink/{model}\",\n  \"provider\": {{\n    \
                 \"flelink\": {{\n      \"npm\": \"@ai-sdk/openai-compatible\",\n      \"name\": \"FLE Link\",\n      \
                 \"options\": {{ \"baseURL\": \"{base}/v1\"{oc_key} }},\n      \"models\": {{ \"{model}\": {{ \"name\": \"{model}\" }} }}\n    \
                 }}\n  }}\n}}"
            ),
        },
        Snippet {
            id: "pi",
            title: "pi",
            place: "~/.pi/agent/models.json",
            text: format!(
                "{{\n  \"providers\": {{\n    \"flelink\": {{\n      \"baseUrl\": \"{base}/v1\",\n      \"api\": \"openai-completions\",\n      \
                 \"apiKey\": \"{token}\",\n      \"models\": [{{ \"id\": \"{model}\" }}]\n    }}\n  }}\n}}"
            ),
        },
        Snippet {
            id: "api",
            title: "Any other app",
            place: "settings of the app",
            text: format!(
                "OpenAI-compatible:    {base}/v1   (Chat Completions and Responses)\nAnthropic-compatible: {base}   (Messages)\n\
                 Model: {model}\nAPI key: {api_key}"
            ),
        },
        Snippet {
            id: "mcp",
            title: "Let the agent drive FLE Link (MCP)",
            place: "shell",
            text: "# Claude Code\nclaude mcp add flelink -- flelink mcp\n\n# Codex CLI: in ~/.codex/config.toml\n\
                   [mcp_servers.flelink]\ncommand = \"flelink\"\nargs = [\"mcp\"]\n\n\
                   # OpenCode: in opencode.json\n\"mcp\": { \"flelink\": { \"type\": \"local\", \"command\": [\"flelink\", \"mcp\"] } }"
                .into(),
        },
    ]
}

/// What is serving on this machine: the Studio (port 8642 and the next ones) with a loaded model, else an engine that
/// `flelink run` started (port 8080 and the next ones). The base address and the model id the API reports.
pub fn find_running() -> Option<(String, String)> {
    if let Some(base) = studio_said() {
        if let Some(m) = model_at(&base) {
            return Some((base, m));
        }
    }
    for port in (8642..8646).chain(8080..8090) {
        let base = format!("http://127.0.0.1:{port}");
        if let Some(m) = model_at(&base) {
            return Some((base, m));
        }
    }
    None
}

/// Where the Studio or the desktop app says it is (`<data>/studio.json`), also when 8642 was taken and it chose another
/// port. Only an http(s) address on this machine counts.
fn studio_said() -> Option<String> {
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(crate::data_dir().join("studio.json")).ok()?)
            .ok()?;
    let base = v["url"].as_str()?.trim_end_matches('/').to_string();
    (base.starts_with("http://127.0.0.1:") || base.starts_with("https://127.0.0.1:"))
        .then_some(base)
}

/// The address of a Studio or app that runs on this machine, with or without a model: what `flelink connect` prints
/// when nothing serves yet, so the setting is right once a model is loaded.
pub fn studio_running() -> Option<String> {
    let base = studio_said()?;
    let c = reqwest::blocking::Client::builder()
        .timeout(Duration::from_millis(700))
        .danger_accept_invalid_certs(true) // its own certificate, on this machine
        .build()
        .ok()?;
    let v: serde_json::Value = c.get(format!("{base}/api/ping")).send().ok()?.json().ok()?;
    (v["app"] == "fle-studio").then_some(base)
}

/// The context the server at `base` gives a request, in tokens: llama-server's `/props`, else the Studio's
/// `/api/engine`. None when neither says.
pub fn context_at(base: &str) -> Option<u64> {
    let c = reqwest::blocking::Client::builder()
        .timeout(Duration::from_millis(1500))
        .danger_accept_invalid_certs(true) // a Studio's own certificate, on this machine
        .default_headers(crate::server::auth_headers_for(base))
        .build()
        .ok()?;
    let base = base.trim_end_matches('/').trim_end_matches("/v1");
    let get = |path: &str| -> Option<serde_json::Value> {
        c.get(format!("{base}{path}"))
            .send()
            .ok()?
            .error_for_status()
            .ok()?
            .json()
            .ok()
    };
    get("/props")
        .and_then(|p| p["default_generation_settings"]["n_ctx"].as_u64())
        .or_else(|| get("/api/engine").and_then(|e| e["n_ctx"].as_u64()))
}

/// Does the server at `base` ask for an API key (`/v1/models` answers 401 without one)?
pub fn needs_key(base: &str) -> bool {
    let Ok(c) = reqwest::blocking::Client::builder()
        .timeout(Duration::from_millis(1500))
        .build()
    else {
        return false;
    };
    let base = base.trim_end_matches('/').trim_end_matches("/v1");
    c.get(format!("{base}/v1/models"))
        .send()
        .is_ok_and(|r| r.status().as_u16() == 401)
}

/// The model id an OpenAI-compatible server at `base` reports first (`GET /v1/models`).
pub fn model_at(base: &str) -> Option<String> {
    let c = reqwest::blocking::Client::builder()
        .timeout(Duration::from_millis(700))
        .default_headers(crate::server::auth_headers_for(base))
        .build()
        .ok()?;
    let base = base.trim_end_matches('/').trim_end_matches("/v1");
    let v: serde_json::Value = c
        .get(format!("{base}/v1/models"))
        .send()
        .ok()?
        .json()
        .ok()?;
    v["data"][0]["id"].as_str().map(String::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_server_with_a_key_gets_it_in_every_setting() {
        let s = snippets_with_key("http://127.0.0.1:8080", "qwen", Some("k3y0123456789abc"));
        let get = |id: &str| s.iter().find(|x| x.id == id).unwrap().text.clone();
        assert!(get("claude").contains("ANTHROPIC_AUTH_TOKEN=k3y0123456789abc"));
        assert!(get("pi").contains("\"apiKey\": \"k3y0123456789abc\""));
        assert!(get("opencode").contains("\"apiKey\": \"k3y0123456789abc\""));
        assert!(get("codex").contains("env_key = \"FLELINK_API_KEY\""));
        assert!(get("codex").contains("FLELINK_API_KEY=k3y0123456789abc"));
        assert!(get("api").contains("API key: k3y0123456789abc"));
        assert!(!get("api").contains("none needed"));
        // without a key nothing changes
        assert!(snippets("http://127.0.0.1:8080", "q")
            .iter()
            .any(|x| x.text.contains("none needed")));
    }
    #[test]
    fn every_tool_gets_the_address_in_the_shape_it_expects() {
        let s = snippets("http://127.0.0.1:8080/v1/", "qwen");
        let get = |id: &str| s.iter().find(|x| x.id == id).unwrap().text.clone();
        // Anthropic clients add /v1/messages themselves: the base has no /v1
        assert!(get("claude").contains("ANTHROPIC_BASE_URL=http://127.0.0.1:8080\n"));
        assert!(get("codex").contains("base_url = \"http://127.0.0.1:8080/v1\""));
        assert!(get("codex").contains("wire_api = \"responses\""));
        let oc: serde_json::Value = serde_json::from_str(&get("opencode")).unwrap();
        assert_eq!(
            oc["provider"]["flelink"]["options"]["baseURL"],
            "http://127.0.0.1:8080/v1"
        );
        assert_eq!(oc["model"], "flelink/qwen");
        let pi: serde_json::Value = serde_json::from_str(&get("pi")).unwrap();
        assert_eq!(pi["providers"]["flelink"]["models"][0]["id"], "qwen");
        // a title with spaces stays one word for the shell, a quote does not break the JSON
        let s = snippets("http://127.0.0.1:8642", "Llama 3.2 1B \"Instruct\"");
        assert!(s[0]
            .text
            .contains("ANTHROPIC_MODEL='Llama 3.2 1B \"Instruct\"'"));
        let pi: serde_json::Value = serde_json::from_str(&s[3].text).unwrap();
        assert_eq!(
            pi["providers"]["flelink"]["models"][0]["id"],
            "Llama 3.2 1B \"Instruct\""
        );
    }
}
