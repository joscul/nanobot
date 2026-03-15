mod agent;
mod tools;

use anyhow::Result;
use std::io::{self, Write};

#[tokio::main]
async fn main() -> Result<()> {
    let api_key = get_or_prompt_api_key()?;

    agent::run(&api_key).await
}

fn get_or_prompt_api_key() -> Result<String> {
    dotenvy::dotenv().ok();

    if let Ok(key) = std::env::var("OPENAI_API_KEY") {
        if !key.trim().is_empty() {
            return Ok(key.trim().to_string());
        }
    }

    print!("Enter your OpenAI API key: ");
    io::stdout().flush()?;

    let mut key = String::new();
    io::stdin().read_line(&mut key)?;
    let key = key.trim().to_string();

    if key.is_empty() {
        anyhow::bail!("API key cannot be empty");
    }

    std::fs::write(".env", format!("OPENAI_API_KEY={}\n", key))?;
    println!("API key saved to .env\n");

    Ok(key)
}
