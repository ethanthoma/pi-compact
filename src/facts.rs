//! Reduce correlated calls and results into branch-local observations. A check
//! is a snapshot of observed mutations, not proof it covers every changed path.
use crate::{Check, changed_paths, clip};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum Operation {
    Read,
    Change(Vec<String>),
    Check(String),
}

#[derive(Deserialize, Serialize)]
struct Pending {
    tool: String,
    operation: Operation,
}

#[derive(Deserialize, Serialize)]
struct FileFact {
    path: String,
    revision: Option<String>,
    source: String,
    generation: u64,
}

#[derive(Deserialize, Serialize)]
pub struct Observation {
    path: String,
    source: String,
}

#[derive(Default, Deserialize, Serialize)]
pub struct Facts {
    generation: u64,
    files: Vec<FileFact>,
    // A compaction boundary can separate an invocation from its result.
    pending: HashMap<String, Pending>,
}

impl Facts {
    pub fn observe_call(&mut self, block: &Value) {
        let (Some(id), Some(tool)) = (block["id"].as_str(), block["name"].as_str()) else {
            return;
        };
        let args = &block["arguments"];
        let operation = match tool {
            "read" => Operation::Read,
            "edit" | "write" | "apply_patch" => Operation::Change(
                changed_paths(args)
                    .into_iter()
                    .filter(|p| p.len() <= 512)
                    .take(50)
                    .collect(),
            ),
            "bash" => {
                let Some(command) = args["command"].as_str() else {
                    return;
                };
                if command.len() > 512
                    || ![
                        "cargo test",
                        "cargo check",
                        "cargo clippy",
                        "npm test",
                        "pytest",
                        "nix build",
                    ]
                    .iter()
                    .any(|prefix| {
                        command == *prefix
                            || command
                                .strip_prefix(prefix)
                                .is_some_and(|tail| tail.starts_with(' '))
                    })
                {
                    return;
                }
                Operation::Check(command.to_owned())
            }
            _ => return,
        };
        if id.len() <= 512 && self.pending.len() < 64 {
            self.pending.insert(
                id.to_owned(),
                Pending {
                    tool: tool.to_owned(),
                    operation,
                },
            );
        }
    }

    pub fn observe_result(
        &mut self,
        entry: &Value,
        checks: &mut Vec<Check>,
        files: &mut Vec<String>,
    ) {
        let msg = &entry["message"];
        let Some(id) = msg["toolCallId"].as_str() else {
            return;
        };
        let Some(call) = self.pending.remove(id) else {
            return;
        };
        let Some(failed) = msg["isError"].as_bool() else {
            return;
        };
        if msg["toolName"] != call.tool {
            return;
        }
        let source = entry["id"].as_str().unwrap_or(id);
        let outcome = &entry["outcome"];
        match call.operation {
            Operation::Check(command) => {
                checks.retain(|c| c.command != command);
                checks.push(Check {
                    failed,
                    stale: false,
                    source: clip(source, 128),
                    inputs: self
                        .files
                        .iter()
                        .filter(|f| command.split_whitespace().any(|arg| arg == f.path))
                        .map(|f| Observation {
                            path: f.path.clone(),
                            source: f.source.clone(),
                        })
                        .collect(),
                    command,
                    generation: self.generation,
                });
                checks.drain(..checks.len().saturating_sub(8));
            }
            _ if failed || outcome["kind"] == "error" => (),
            Operation::Read => {
                if let (Some(path), Some(revision)) =
                    (outcome["path"].as_str(), outcome["revision"].as_str())
                    && self.files.iter().any(|f| {
                        f.path == path && f.revision.as_deref().is_some_and(|old| old != revision)
                    })
                {
                    self.change(path, Some(revision), source, checks);
                }
            }
            Operation::Change(paths) => {
                if outcome["changed"] == false {
                    return;
                }
                if let Some(results) = outcome["files"].as_array() {
                    for result in results.iter().take(50) {
                        if let Some(path) = result["path"].as_str()
                            && result["changed"] != false
                        {
                            self.change(path, result["revision"].as_str(), source, checks);
                            files.push(path.to_owned());
                        }
                    }
                } else if let Some(path) = outcome["path"].as_str() {
                    self.change(path, outcome["revision"].as_str(), source, checks);
                    files.push(path.to_owned());
                } else {
                    for path in paths {
                        self.change(&path, None, source, checks);
                        files.push(path);
                    }
                }
            }
        }
    }

    pub fn change(
        &mut self,
        path: &str,
        revision: Option<&str>,
        source: &str,
        checks: &mut [Check],
    ) {
        self.generation = self.generation.saturating_add(1);
        for check in checks {
            check.stale = true;
        }
        self.files.retain(|f| f.path != path);
        if path.len() <= 512 {
            self.files.push(FileFact {
                path: path.to_owned(),
                revision: revision.filter(|s| s.len() <= 128).map(str::to_owned),
                source: clip(source, 128),
                generation: self.generation,
            });
            self.files.drain(..self.files.len().saturating_sub(50));
        }
    }

    pub fn check_summary(&self, check: &Check) -> String {
        let status = if check.failed {
            "reported error"
        } else {
            "returned without error"
        };

        let stale = if check.stale {
            " before later edits"
        } else {
            ""
        };
        let changed = check.inputs.iter().find(|input| {
            self.files
                .iter()
                .any(|file| file.path == input.path && file.generation > check.generation)
        });
        let mut line = format!("{status}{stale}: {}", check.command);
        if let Some(input) = changed {
            line.push_str(&format!(" (explicit path changed since @{})", input.source));
        }
        if !check.source.is_empty() {
            line.push_str(&format!(" @{}", check.source));
        }
        if check.stale {
            for file in self
                .files
                .iter()
                .rev()
                .filter(|file| file.generation > check.generation)
                .take(2)
            {
                line.push_str(&format!(" → {} @{}", file.path, file.source));
            }
        }
        line
    }

    pub fn describe(&self, path: &str) -> String {
        match self.files.iter().find(|f| f.path == path) {
            None => path.to_owned(),
            Some(f) => format!(
                "{} {} @{}",
                path,
                f.revision.as_deref().unwrap_or("revision unknown"),
                f.source
            ),
        }
    }
}
