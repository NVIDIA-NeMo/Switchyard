// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::ops::Range;

use ruff_python_ast::Stmt;

pub(super) struct Method {
    pub name: String,
    pub lines: Range<usize>,
}

pub(super) struct Read {
    pub methods: Vec<Method>,
    pub numbered: String,
}

impl Read {
    pub fn parse(text: &str) -> Option<Self> {
        let mut lines: Vec<_> = text.lines().collect();
        // cat -n and nl -ba prefix each source line with its line number and a tab.
        let split_number =
            |line: &str| -> Option<usize> { line.split_once('\t')?.0.trim().parse().ok() };
        if let Some(first) = split_number(lines.first()?) {
            for (index, line) in lines.iter_mut().enumerate() {
                if split_number(line)? != first.checked_add(index)? {
                    return None;
                }
                *line = line.split_once('\t')?.1;
            }
        }
        let numbered = lines
            .iter()
            .enumerate()
            .map(|(i, line)| format!("{:6}\t{line}", i + 1))
            .collect::<Vec<_>>()
            .join("\n");
        let mut nonempty = lines.iter().filter(|l| !l.trim().is_empty());
        let first = nonempty.next()?;
        let mut indent = &first[..first.len() - first.trim_start_matches([' ', '\t']).len()];
        for line in nonempty {
            while !line.starts_with(indent) {
                indent = &indent[..indent.len() - 1];
            }
        }
        let mut source = String::new();
        let mut starts = Vec::with_capacity(lines.len());
        for line in lines {
            starts.push(source.len());
            source.push_str(line.strip_prefix(indent).unwrap_or(line));
            source.push('\n');
        }
        let module = ruff_python_parser::parse_module(&source).ok()?;
        let mut methods = Vec::new();
        collect(&module.syntax().body, "", &starts, &mut methods);
        (!methods.is_empty()).then_some(Self { methods, numbered })
    }
}

fn collect(stmts: &[Stmt], prefix: &str, starts: &[usize], methods: &mut Vec<Method>) {
    for stmt in stmts {
        match stmt {
            Stmt::FunctionDef(f) => {
                let start = f
                    .decorator_list
                    .first()
                    .map_or(f.range.start(), |d| d.range.start());
                let first = starts.partition_point(|&pos| pos <= usize::from(start)) - 1;
                let end = starts.partition_point(|&pos| pos < usize::from(f.range.end()));
                methods.push(Method {
                    name: format!("{prefix}{}", f.name),
                    lines: first..end,
                });
            }
            Stmt::ClassDef(c) => collect(&c.body, &format!("{prefix}{}.", c.name), starts, methods),
            _ => {}
        }
    }
}

pub(super) fn render(original: &str, kept: &[Range<usize>]) -> Option<String> {
    let lines: Vec<_> = original.split_inclusive('\n').collect();
    let mut result = String::new();
    let mut pos = 0;
    for range in kept {
        if range.start > pos {
            result.push_str(&format!("(filtered {} lines)\n", range.start - pos));
        }
        for line in &lines[range.clone()] {
            result.push_str(line);
        }
        pos = range.end;
    }
    if pos < lines.len() {
        result.push_str(&format!("(filtered {} lines)", lines.len() - pos));
        if original.ends_with('\n') {
            result.push('\n');
        }
    }
    (result.len() < original.len()).then_some(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbered_decorated_methods_keep_original_lines() {
        let text = "  10\t    class C:\r\n  11\t        @wrapper\r\n  12\t        async def first(self):\r\n  13\t            return 'é'\r\n  14\t        def second(self):\r\n  15\t            return 'unrelated content'\r\n";
        let read = Read::parse(text).unwrap();
        assert_eq!(read.methods[0].name, "C.first");
        assert_eq!(read.methods[0].lines, 1..4);
        let output = render(text, &[read.methods[0].lines.clone()]).unwrap();
        assert!(output.contains("  11\t        @wrapper\r\n"));
        assert!(output.contains("  13\t            return 'é'\r\n"));
        assert!(!output.contains("second"));
        assert!(Read::parse("1\tdef f():\n4\t    pass").is_none());
        assert!(Read::parse("def f(").is_none());
    }
}
