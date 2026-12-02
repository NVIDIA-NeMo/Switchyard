// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Static inspection of literal file accesses and measurement labels in Python snippets.

use std::collections::HashMap;

use ruff_python_ast::{
    self as ast, Expr, Stmt,
    visitor::{self, Visitor},
};

use super::shell::regex;

#[derive(Default)]
pub(super) struct Facts {
    pub reads: Vec<String>,
    pub writes: Vec<String>,
    pub measurement: bool,
}

#[derive(Default)]
struct Calls<'a> {
    depth: usize,
    assignments: Vec<(usize, &'a ast::StmtAssign)>,
    calls: Vec<&'a ast::ExprCall>,
}

impl<'a> Visitor<'a> for Calls<'a> {
    fn visit_stmt(&mut self, node: &'a Stmt) {
        if let Stmt::Assign(assignment) = node {
            self.assignments.push((self.depth, assignment));
        }
        let depth = self.depth;
        self.depth += 1;
        if let Stmt::If(stmt) = node {
            self.visit_expr(&stmt.test);
            visitor::walk_body(self, &stmt.body);
            // CPython represents each elif as another nested If node.
            for clause in &stmt.elif_else_clauses {
                if let Some(test) = &clause.test {
                    self.depth += 1;
                    self.visit_expr(test);
                }
                visitor::walk_body(self, &clause.body);
            }
        } else {
            visitor::walk_stmt(self, node);
        }
        self.depth = depth;
    }

    fn visit_except_handler(&mut self, node: &'a ast::ExceptHandler) {
        self.depth += 1;
        visitor::walk_except_handler(self, node);
        self.depth -= 1;
    }

    fn visit_match_case(&mut self, node: &'a ast::MatchCase) {
        self.depth += 1;
        visitor::walk_match_case(self, node);
        self.depth -= 1;
    }

    fn visit_expr(&mut self, node: &'a Expr) {
        if let Expr::Call(call) = node {
            self.calls.push(call);
        }
        visitor::walk_expr(self, node);
    }
}

fn name(expr: &Expr) -> &str {
    match expr {
        Expr::Name(expr) => expr.id.as_str(),
        Expr::Attribute(expr) => expr.attr.as_str(),
        _ => "",
    }
}

fn string(expr: &Expr) -> Option<&str> {
    match expr {
        Expr::StringLiteral(expr) => Some(expr.value.to_str()),
        _ => None,
    }
}

fn is_constant(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::StringLiteral(_)
            | Expr::BytesLiteral(_)
            | Expr::NumberLiteral(_)
            | Expr::BooleanLiteral(_)
            | Expr::NoneLiteral(_)
            | Expr::EllipsisLiteral(_)
    )
}

fn literal(expr: &Expr, names: &HashMap<&str, String>) -> Option<String> {
    match expr {
        Expr::Name(expr) => names.get(expr.id.as_str()).cloned(),
        Expr::Call(expr) if name(&expr.func) == "Path" => expr
            .arguments
            .args
            .first()
            .and_then(|arg| literal(arg, names)),
        _ => string(expr).map(str::to_owned),
    }
}

fn measurement(label: &str) -> bool {
    regex!(r"(?i)cosine|similarity|\bcos\b|rmse|rms|score|accuracy|loss|mse|benchmark")
        .is_match(label)
}

fn measurement_label(expr: &Expr) -> bool {
    if let Some(label) = string(expr) {
        return measurement(label);
    }
    if let Expr::FString(expr) = expr {
        let mut label = String::new();
        for part in &expr.value {
            match part {
                ast::FStringPart::Literal(part) => label.push_str(part.as_str()),
                ast::FStringPart::FString(part) => {
                    for element in &part.elements {
                        match element {
                            ast::InterpolatedStringElement::Literal(part) => {
                                label.push_str(&part.value)
                            }
                            ast::InterpolatedStringElement::Interpolation(element) => {
                                if let Some(debug) = &element.debug_text {
                                    label.push_str(debug.as_str());
                                }
                                if measurement(&label) {
                                    return true;
                                }
                                label.clear();
                            }
                        }
                    }
                }
            }
        }
        return measurement(&label);
    }
    false
}

pub(super) fn facts(source: &str) -> Facts {
    let mut facts = Facts::default();
    if source.chars().count() > 200_000 {
        return facts;
    }
    let tree = ruff_python_parser::parse_module(source).or_else(|_| {
        let repaired = regex!(r"\$\{?\w+\}?").replace_all(source, "0");
        ruff_python_parser::parse_module(&repaired)
    });
    let Ok(tree) = tree else {
        return facts;
    };
    let mut nodes = Calls::default();
    for stmt in &tree.syntax().body {
        nodes.visit_stmt(stmt);
    }
    // ast.walk visits outer assignments before nested assignments.
    nodes.assignments.sort_by_key(|(depth, _)| *depth);
    let mut names = HashMap::new();
    for (_, assignment) in nodes.assignments {
        if let [Expr::Name(target)] = assignment.targets.as_slice()
            && let Some(value) = literal(&assignment.value, &names)
        {
            names.insert(target.id.as_str(), value);
        }
    }
    for call in nodes.calls {
        let name = name(&call.func);
        let args = call.arguments.args.as_ref();
        let receiver = match &*call.func {
            Expr::Attribute(expr) => literal(&expr.value, &names),
            _ => None,
        };
        let (path, mode_args) = if matches!(
            name,
            "read_text" | "read_bytes" | "write_text" | "write_bytes"
        ) || name == "open" && receiver.is_some()
        {
            (receiver, args)
        } else if matches!(name, "open" | "load") {
            (
                args.first().and_then(|arg| literal(arg, &names)),
                args.get(1..).unwrap_or_default(),
            )
        } else {
            (None, &[][..])
        };
        if let Some(path) = path {
            let mode = call
                .arguments
                .keywords
                .iter()
                .find(|kw| {
                    kw.arg.as_ref().is_some_and(|arg| arg.as_str() == "mode")
                        && is_constant(&kw.value)
                })
                .map(|kw| string(&kw.value))
                .unwrap_or_else(|| {
                    if name == "open" {
                        mode_args.first().map(string).unwrap_or(Some("r"))
                    } else {
                        Some("r")
                    }
                });
            if name.starts_with("write_")
                || mode.is_some_and(|mode| mode.contains(['w', 'a', 'x', '+']))
            {
                facts.writes.push(path);
            } else {
                facts.reads.push(path);
            }
        }
        if name == "print" {
            facts.measurement |= args.iter().any(measurement_label);
        }
    }
    facts
}
