use anyhow::{anyhow, Result};
use std::process::{Command, Stdio};
use std::time::Duration;

const ALLOWED_COMMANDS: &[&str] = &[
    // filesystem
    "ls", "find", "stat", "du", "touch", "cp", "mv", "rm", "mkdir", "cd", "pwd",
    // text viewing
    "cat", "head", "tail",
    // text processing
    "grep", "sed", "awk", "cut", "tr", "sort", "uniq", "wc", "xargs", "tee",
    // data
    "jq", "python3",
    // network
    "curl", "wget",
    // archives
    "tar", "unzip", "gunzip",
    // utilities
    "echo", "date", "which", "env",
];

const SEARCH_MODEL: &str = "gpt-5-nano-2025-08-07";

/// Performs a web search by calling the OpenAI Responses API with the
/// built-in web_search_preview tool, then returns the plain-text answer.
pub async fn web_search(api_key: &str, query: &str) -> Result<String> {
    let client = reqwest::Client::new();

    let body = serde_json::json!({
        "model": SEARCH_MODEL,
        "tools": [{"type": "web_search_preview"}],
        "input": query
    });

    let resp = client
        .post("https://api.openai.com/v1/responses")
        .header("Authorization", format!("Bearer {}", api_key))
        .header("Content-Type", "application/json")
        .json(&body)
        .send()
        .await?;

    let json: serde_json::Value = resp.json().await?;

    // Only treat "error" as fatal when it is actually set (non-null)
    if let Some(err) = json.get("error") {
        if !err.is_null() {
            return Err(anyhow!("Web search API error: {}", err));
        }
    }

    // Walk output[] → type=="message" → content[] → type=="output_text"
    if let Some(outputs) = json["output"].as_array() {
        for item in outputs {
            if item["type"].as_str() == Some("message") {
                if let Some(contents) = item["content"].as_array() {
                    for c in contents {
                        if c["type"].as_str() == Some("output_text") {
                            let text = match c["text"].as_str() {
                                Some(t) => t.to_string(),
                                None => continue,
                            };

                            // Collect citation URLs from annotations and append
                            // them as an explicit Sources list so the agent
                            // always has raw URLs to act on.
                            let mut sources: Vec<String> = Vec::new();
                            if let Some(annotations) = c["annotations"].as_array() {
                                for ann in annotations {
                                    if ann["type"].as_str() == Some("url_citation") {
                                        if let (Some(url), Some(title)) = (
                                            ann["url"].as_str(),
                                            ann["title"].as_str(),
                                        ) {
                                            sources.push(format!("- {} — {}", title, url));
                                        }
                                    }
                                }
                            }

                            if sources.is_empty() {
                                return Ok(text);
                            }
                            return Ok(format!(
                                "{}\n\nSources:\n{}",
                                text,
                                sources.join("\n")
                            ));
                        }
                    }
                }
            }
        }
    }

    // Fallback: dump the raw response so we can see what went wrong
    Ok(format!("No results parsed. Raw response: {}", json))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Dumps the raw Responses API JSON so we can inspect the full structure.
    /// Run with:  cargo test -- --nocapture
    #[tokio::test]
    async fn test_web_search_raw() {
        dotenvy::dotenv().ok();
        let api_key = std::env::var("OPENAI_API_KEY")
            .expect("OPENAI_API_KEY must be set to run this test");

        let client = reqwest::Client::new();
        let body = serde_json::json!({
            "model": SEARCH_MODEL,
            "tools": [{"type": "web_search_preview"}],
            "input": "latest Rust programming language release"
        });

        let resp = client
            .post("https://api.openai.com/v1/responses")
            .header("Authorization", format!("Bearer {}", api_key))
            .header("Content-Type", "application/json")
            .json(&body)
            .send()
            .await
            .expect("request failed");

        let json: serde_json::Value = resp.json().await.expect("bad json");
        println!("{}", serde_json::to_string_pretty(&json).unwrap());
    }
}

/// Writes text content to a file, creating parent directories as needed.
pub fn write_file(path: &str, content: &str) -> Result<String> {
    let p = std::path::Path::new(path);
    if let Some(parent) = p.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(p, content)?;
    Ok(format!("Written {} bytes to {}", content.len(), path))
}

/// Wrap a string in single quotes for use in a shell command, escaping any
/// single quotes within it.
fn shell_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}

/// Executes one of the whitelisted terminal commands and returns its output.
pub fn run_command(command: &str, args: &[String]) -> Result<String> {
    // The model sometimes packs args into the command string (e.g. "ls -la").
    // Split only to extract the binary name for validation.
    let binary = command.split_whitespace().next().unwrap_or(command);

    if !ALLOWED_COMMANDS.contains(&binary) {
        return Err(anyhow!(
            "Command '{}' is not allowed. Allowed: {}",
            binary,
            ALLOWED_COMMANDS.join(", ")
        ));
    }

    // `cd` must mutate the process working directory, not spawn a subshell.
    // Prefer explicit args[0] so spaces in paths are preserved.
    if binary == "cd" {
        let dir = args
            .first()
            .map(|s| s.as_str())
            .or_else(|| command.split_whitespace().nth(1))
            .unwrap_or(".");
        std::env::set_current_dir(dir)?;
        let cwd = std::env::current_dir()?;
        return Ok(format!("Changed directory to {}", cwd.display()));
    }

    // Shell metacharacters are only meaningful in the command string itself,
    // not in argument values.
    let has_shell_metachar = command.contains('|')
        || command.contains('>')
        || command.contains('<')
        || command.contains(';')
        || command.contains('&');

    let timeout = if matches!(binary, "curl" | "wget" | "python3") {
        Duration::from_secs(120)
    } else {
        Duration::from_secs(15)
    };

    let mut child = if has_shell_metachar {
        // Shell mode: build a quoted command string and let sh handle it.
        let full_cmd = if args.is_empty() {
            command.to_string()
        } else {
            let quoted: Vec<String> = args.iter().map(|a| shell_quote(a)).collect();
            format!("{} {}", command, quoted.join(" "))
        };
        Command::new("sh")
            .args(["-c", &full_cmd])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?
    } else if args.is_empty() {
        // No explicit args: split the command string on whitespace.
        let mut parts = command.split_whitespace();
        let bin = parts.next().unwrap_or(command);
        let inline: Vec<&str> = parts.collect();
        Command::new(bin)
            .args(&inline)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?
    } else {
        // Explicit args: pass them directly — no splitting, spaces preserved.
        let mut parts = command.split_whitespace();
        let bin = parts.next().unwrap_or(command);
        let inline: Vec<&str> = parts.collect();
        Command::new(bin)
            .args(inline)
            .args(args)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?
    };

    // Wait up to TIMEOUT, then kill the process if it hasn't finished.
    let output = {
        let start = std::time::Instant::now();
        loop {
            match child.try_wait()? {
                Some(_) => break child.wait_with_output()?,
                None if start.elapsed() >= timeout => {
                    let _ = child.kill();
                    return Ok(format!("(timeout: command exceeded {}s)", timeout.as_secs()));
                }
                None => std::thread::sleep(Duration::from_millis(50)),
            }
        }
    };

    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();

    if !output.status.success() {
        if stderr.is_empty() {
            return Ok(format!("(exit {})\n{}", output.status, stdout));
        }
        return Ok(format!(
            "(exit {})\nstdout: {}\nstderr: {}",
            output.status, stdout, stderr
        ));
    }

    Ok(if stdout.is_empty() { "(no output)".into() } else { stdout })
}
