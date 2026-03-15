use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::io::{self, Write};

use crate::tools;

const MODEL: &str = "gpt-5-nano-2025-08-07";
const API_URL: &str = "https://api.openai.com/v1/chat/completions";

// Pricing per million tokens (update if model pricing changes)
const COST_PER_M_INPUT: f64 = 0.15;
const COST_PER_M_OUTPUT: f64 = 0.60;

#[derive(Default)]
struct Usage {
    input_tokens: u64,
    output_tokens: u64,
}

impl Usage {
    fn add_from_response(&mut self, json: &Value) {
        if let Some(usage) = json.get("usage") {
            self.input_tokens += usage["prompt_tokens"].as_u64().unwrap_or(0);
            self.output_tokens += usage["completion_tokens"].as_u64().unwrap_or(0);
        }
    }

    fn cost(&self) -> f64 {
        (self.input_tokens as f64 / 1_000_000.0) * COST_PER_M_INPUT
            + (self.output_tokens as f64 / 1_000_000.0) * COST_PER_M_OUTPUT
    }

    fn print_step(&self, step_input: u64, step_output: u64) {
        let step_cost = (step_input as f64 / 1_000_000.0) * COST_PER_M_INPUT
            + (step_output as f64 / 1_000_000.0) * COST_PER_M_OUTPUT;
        println!(
            "  [tokens: {}↑ {}↓  |  step: ${:.4}  |  total: {}↑ {}↓ ${:.4}]",
            step_input, step_output, step_cost,
            self.input_tokens, self.output_tokens, self.cost()
        );
    }
}

// ── Types ──────────────────────────────────────────────────────────────────

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct Message {
    pub role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub call_type: String,
    pub function: FunctionCall,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct FunctionCall {
    pub name: String,
    pub arguments: String,
}

/// Outcome of a `task_done` or `task_failed` tool call.
enum StopSignal {
    Success(String),
    Failure(String),
}

// ── Entry point ────────────────────────────────────────────────────────────

pub async fn run(api_key: &str) -> Result<()> {
    let client = reqwest::Client::new();

    println!("╔══════════════════════════════════════╗");
    println!("║  Nanobot                             ║");
    println!("║  Model : {:<28}║", MODEL);
    println!("╚══════════════════════════════════════╝");
    println!("Press Ctrl+D to send. Ctrl+D on empty input to quit.\n");

    loop {
        print!("You: ");
        io::stdout().flush()?;

        let input = read_multiline()?;

        if input.is_empty() {
            continue;
        }
        if input == "exit" {
            println!("Goodbye!");
            break;
        }

        let mut usage = Usage::default();

        println!("\n── Planning ─────────────────────────────────");
        let (plan, plan_json) = make_plan(&client, api_key, &input).await?;
        usage.add_from_response(&plan_json);
        let pu = &plan_json["usage"];
        usage.print_step(
            pu["prompt_tokens"].as_u64().unwrap_or(0),
            pu["completion_tokens"].as_u64().unwrap_or(0),
        );
        println!("\n{}\n", plan);

        println!("── Executing ────────────────────────────────");
        let mut messages = execution_context(&input, &plan)?;
        execute(&client, api_key, &mut messages, &mut usage).await?;
    }

    Ok(())
}

// ── Prompt loading ─────────────────────────────────────────────────────────

fn load_prompt(filename: &str, vars: &[(&str, &str)]) -> Result<String> {
    let path = format!("prompts/{}", filename);
    let mut text = std::fs::read_to_string(&path)
        .map_err(|e| anyhow!("Could not read prompt file '{}': {}", path, e))?;
    for (key, value) in vars {
        text = text.replace(&format!("{{{{{}}}}}", key), value);
    }
    Ok(text)
}

// ── Planning ───────────────────────────────────────────────────────────────

async fn make_plan(client: &reqwest::Client, api_key: &str, task: &str) -> Result<(String, Value)> {
    let messages = vec![
        Message {
            role: "system".to_string(),
            content: Some(load_prompt("planning_system.txt", &[])?),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        },
        Message {
            role: "user".to_string(),
            content: Some(task.to_string()),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        },
    ];

    let body = serde_json::json!({
        "model": MODEL,
        "messages": messages,
    });

    let resp = client
        .post(API_URL)
        .header("Authorization", format!("Bearer {}", api_key))
        .header("Content-Type", "application/json")
        .json(&body)
        .send()
        .await?;

    let json: Value = resp.json().await?;
    check_api_error(&json)?;

    let text = json["choices"][0]["message"]["content"]
        .as_str()
        .map(|s| s.to_string())
        .ok_or_else(|| anyhow!("Planning response had no content"))?;
    Ok((text, json))
}

// ── Execution ──────────────────────────────────────────────────────────────

fn execution_context(task: &str, plan: &str) -> Result<Vec<Message>> {
    Ok(vec![
        Message {
            role: "system".to_string(),
            content: Some(load_prompt("execution_system.txt", &[])?),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        },
        Message {
            role: "user".to_string(),
            content: Some(load_prompt("execution_user.txt", &[("task", task), ("plan", plan)])?),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        },
    ])
}

async fn execute(
    client: &reqwest::Client,
    api_key: &str,
    messages: &mut Vec<Message>,
    usage: &mut Usage,
) -> Result<()> {
    let tools = tool_definitions();
    let mut step = 0usize;

    loop {
        step += 1;
        let response = call_api(client, api_key, messages, &tools).await?;

        let step_in = response["usage"]["prompt_tokens"].as_u64().unwrap_or(0);
        let step_out = response["usage"]["completion_tokens"].as_u64().unwrap_or(0);
        usage.add_from_response(&response);

        let choice = &response["choices"][0];
        let msg = &choice["message"];

        let content = msg["content"].as_str().map(|s| s.to_string());
        let finish_reason = choice["finish_reason"].as_str().unwrap_or("");

        if finish_reason == "tool_calls" || msg["tool_calls"].is_array() {
            let tool_calls: Vec<ToolCall> = serde_json::from_value(msg["tool_calls"].clone())
                .map_err(|e| anyhow!("Failed to parse tool_calls: {}", e))?;

            println!("\n─── Step {} ──────────────────────────────────", step);
            if let Some(thought) = &content {
                if !thought.trim().is_empty() {
                    println!("  Thought: {}", thought.trim());
                }
            }
            usage.print_step(step_in, step_out);

            messages.push(Message {
                role: "assistant".to_string(),
                content: content.clone(),
                tool_calls: Some(tool_calls.clone()),
                tool_call_id: None,
                name: None,
            });

            let mut stop: Option<StopSignal> = None;

            for tc in &tool_calls {
                let args: Value = serde_json::from_str(&tc.function.arguments)
                    .unwrap_or(Value::Object(Default::default()));

                println!("\n  Tool: {}", tc.function.name);
                println!("  Args: {}", tc.function.arguments);

                let tool_result = match tc.function.name.as_str() {
                    "task_done" => {
                        let summary = args["summary"].as_str().unwrap_or("Task complete.").to_string();
                        stop = Some(StopSignal::Success(summary.clone()));
                        Ok(summary)
                    }
                    "task_failed" => {
                        let reason = args["reason"].as_str().unwrap_or("Unknown failure.").to_string();
                        stop = Some(StopSignal::Failure(reason.clone()));
                        Ok(reason)
                    }
                    _ => execute_tool(api_key, tc).await,
                };

                let result_text = match tool_result {
                    Ok(s) => cap_tool_output(s),
                    Err(e) => format!("Error: {}", e),
                };

                println!("  Result: {}", truncate_for_display(&result_text, 300));

                messages.push(Message {
                    role: "tool".to_string(),
                    content: Some(result_text),
                    tool_calls: None,
                    tool_call_id: Some(tc.id.clone()),
                    name: Some(tc.function.name.clone()),
                });
            }

            if let Some(signal) = stop {
                println!("\n─────────────────────────────────────────────");
                match signal {
                    StopSignal::Success(s) => println!("✓ Done: {}", s),
                    StopSignal::Failure(r) => println!("✗ Failed: {}", r),
                }
                println!("  Total cost: ${:.4} ({}↑ {}↓ tokens)",
                    usage.cost(), usage.input_tokens, usage.output_tokens);
                println!("─────────────────────────────────────────────\n");
                return Ok(());
            }
        } else {
            println!("\n─── Step {} ──────────────────────────────────", step);
            usage.print_step(step_in, step_out);
            if let Some(text) = content {
                println!("\nNanobot: {}\n", text);
            }
            break;
        }
    }

    Ok(())
}

// ── Helpers ────────────────────────────────────────────────────────────────

fn read_multiline() -> Result<String> {
    let mut lines: Vec<String> = Vec::new();
    loop {
        let mut line = String::new();
        let n = io::stdin().read_line(&mut line)?;
        if n == 0 {
            // Ctrl+D: send whatever was typed, or exit if input was empty
            if lines.is_empty() {
                return Ok("exit".to_string());
            }
            break;
        }
        let trimmed = line.trim_end_matches('\n').trim_end_matches('\r').to_string();
        lines.push(trimmed);
    }
    Ok(lines.join("\n").trim().to_string())
}

async fn call_api(
    client: &reqwest::Client,
    api_key: &str,
    messages: &[Message],
    tools: &Value,
) -> Result<Value> {
    let body = serde_json::json!({
        "model": MODEL,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
    });

    let resp = client
        .post(API_URL)
        .header("Authorization", format!("Bearer {}", api_key))
        .header("Content-Type", "application/json")
        .json(&body)
        .send()
        .await?;

    let json: Value = resp.json().await?;
    check_api_error(&json)?;
    Ok(json)
}

fn check_api_error(json: &Value) -> Result<()> {
    if let Some(err) = json.get("error") {
        if !err.is_null() {
            return Err(anyhow!("OpenAI API error: {}", err));
        }
    }
    Ok(())
}

async fn execute_tool(api_key: &str, tc: &ToolCall) -> Result<String> {
    let args: Value = serde_json::from_str(&tc.function.arguments)
        .unwrap_or(Value::Object(Default::default()));

    match tc.function.name.as_str() {
        "web_search" => {
            let query = args["query"]
                .as_str()
                .ok_or_else(|| anyhow!("web_search missing 'query'"))?;
            tools::web_search(api_key, query).await
        }
        "run_command" => {
            let command = args["command"]
                .as_str()
                .ok_or_else(|| anyhow!("run_command missing 'command'"))?;
            let cmd_args: Vec<String> = args["args"]
                .as_array()
                .map(|a| a.iter().filter_map(|v| v.as_str().map(|s| s.to_string())).collect())
                .unwrap_or_default();
            tools::run_command(command, &cmd_args)
        }
        "write_file" => {
            let path = args["path"]
                .as_str()
                .ok_or_else(|| anyhow!("write_file missing 'path'"))?;
            let content = args["content"]
                .as_str()
                .ok_or_else(|| anyhow!("write_file missing 'content'"))?;
            tools::write_file(path, content)
        }
        name => Err(anyhow!("Unknown tool: {}", name)),
    }
}

fn tool_definitions() -> Value {
    serde_json::json!([
        {
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "Search the web for up-to-date information and return a formatted summary.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "The search query string" }
                    },
                    "required": ["query"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "run_command",
                "description": "Run a whitelisted terminal command.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": "The command to run",
                            "enum": [
                                "ls", "find", "stat", "du", "touch", "cp", "mv", "rm", "mkdir", "cd", "pwd",
                                "cat", "head", "tail",
                                "grep", "sed", "awk", "cut", "tr", "sort", "uniq", "wc", "xargs", "tee",
                                "jq", "python3",
                                "curl", "wget",
                                "tar", "unzip", "gunzip",
                                "echo", "date", "which", "env"
                            ]
                        },
                        "args": {
                            "type": "array",
                            "items": { "type": "string" },
                            "description": "Arguments to pass to the command"
                        }
                    },
                    "required": ["command"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Write text content to a file (creates parent directories if needed). Use this to create JSON, CSV, markdown, or any text file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "Relative or absolute file path to write" },
                        "content": { "type": "string", "description": "Text content to write" }
                    },
                    "required": ["path", "content"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "task_done",
                "description": "Call this when the SUCCESS condition from the plan has been met. Stops execution.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "summary": { "type": "string", "description": "What was accomplished" }
                    },
                    "required": ["summary"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "task_failed",
                "description": "Call this when the ERROR condition from the plan has been met or the task cannot proceed. Stops execution.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "reason": { "type": "string", "description": "Why the task failed" }
                    },
                    "required": ["reason"]
                }
            }
        }
    ])
}

/// Hard cap on how much tool output we feed back into the model.
/// Binary files (PDFs etc.) and huge command outputs would blow the context.
const MAX_TOOL_OUTPUT: usize = 8_000;

fn cap_tool_output(s: String) -> String {
    if s.chars().count() <= MAX_TOOL_OUTPUT {
        return s;
    }
    let head: String = s.chars().take(MAX_TOOL_OUTPUT).collect();
    format!(
        "{}\n\n[... output truncated at {} chars — use grep/sed/awk to extract specific parts, or write_file to save and process the data ...]",
        head, MAX_TOOL_OUTPUT
    )
}

fn truncate_for_display(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        format!("{}…", s.chars().take(max_chars).collect::<String>())
    }
}
