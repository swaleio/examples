"""Checks every example workflow against the Swale task-definition catalog.

  python tools/check_workflows.py --catalog <path to a clone of swaleio/task-definitions, with its tags>

For each workflows/<name>/workflow.yaml it checks that the file parses, uses only
the keys the workflow syntax allows, has a description of at most 160 characters,
names compute types Swale offers, gives env, outbound_traffic and workflow_storage
only names and values the syntax allows, and that every task names a released version of
a catalog definition, as swaleio/<definition>@<version>, passes only inputs that
release declares and every input it requires, and runs a definition that needs a
GPU on a GPU compute type and a CPU definition on a CPU one. A release is read
from the catalog's tag <definition>/<version>. A workflow reads files of this
repository only from its own directory, and every file it names there must exist.
An option whose value starts with an expression takes it in the same argument, as
"--name=${{ ... }}", since the value could start with a dash and then be read as
another option. Every Python script must compile, and every workflow directory
needs a README.md.
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

import yaml

COMPUTE_TYPES = {"cpu-2", "cpu-4", "cpu-16", "a100-1", "h100-1"}
GPU_TYPES = {"a100-1", "h100-1"}
WORKFLOW_STORAGE_VALUES = ("read_write", "read_only", "none")
WORKFLOW_KEYS = {"name", "description", "compute_type", "inputs", "blocks", "entry_point", "env", "outbound_traffic",
                 "workflow_storage"}
TASK_KEYS = {"name", "uses", "compute_type", "start_on", "terminate_on", "args", "image_credentials", "if", "for_each",
             "env", "outbound_traffic", "workflow_storage"}
OUTBOUND_TRAFFIC_KEYS = {"internet", "tasks"}
NAME_RE = re.compile(r"^[A-Za-z0-9 ._-]{1,100}$")
ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\Z")
EXPR_RE = re.compile(r"\$\{\{\s*(.*?)\s*\}\}")
# A path in the clone of this repository, as {examples}/... or {storage}/examples/...
REPO_PATH_RE = re.compile(r"(?:\{examples\}|\}/examples)/([^\s\"',)]+)")
# An option followed by an expression as its own argument, in a Python list or a shell command.
SPLIT_OPTION_RE = re.compile(r"(?<![\w-])(--[A-Za-z0-9][A-Za-z0-9-]*)(?:\",\s*f?\"|\s+[\"']?)(\$\{\{.*?\}\})")


def load_definition(catalog, name, version):
    shown = subprocess.run(["git", "-C", str(catalog), "show", f"refs/tags/{name}/{version}:tasks/{name}/task.md"],
                           capture_output=True, text=True, encoding="utf-8")
    if shown.returncode != 0:
        return None
    text = shown.stdout
    front = yaml.safe_load(text.split("---", 2)[1])
    compute = re.search(r"## Compute\s+\*\*(GPU required|GPU recommended|CPU)\.\*\*", text)
    front["_compute"] = compute.group(1) if compute else None
    return front


def check_env(env, where):
    if env is None:
        return []
    if not isinstance(env, dict):
        return [f"{where}: env must be a map of names to values"]
    errors = []
    for name, value in env.items():
        if not ENV_NAME_RE.match(str(name)):
            errors.append(f"{where}: env name {name!r} must be letters, digits and '_', not starting with a digit")
        if isinstance(value, (dict, list)):
            errors.append(f"{where}: env {name!r} must be a single value")
    return errors


def check_task_access(owner, where):
    errors = []
    traffic = owner.get("outbound_traffic")
    if traffic is not None and not isinstance(traffic, dict):
        errors.append(f"{where}: outbound_traffic must be a map holding internet and tasks")
    elif traffic:
        unknown = set(traffic) - OUTBOUND_TRAFFIC_KEYS
        if unknown:
            errors.append(f"{where}: unknown outbound_traffic keys {sorted(unknown, key=str)}")
        for name in sorted(OUTBOUND_TRAFFIC_KEYS & set(traffic)):
            if not isinstance(traffic[name], (bool, type(None))):
                errors.append(f"{where}: outbound_traffic {name} {traffic[name]!r} must be true or false")
    storage = owner.get("workflow_storage")
    if storage is not None and storage not in WORKFLOW_STORAGE_VALUES:
        errors.append(f"{where}: workflow_storage {storage!r} must be one of {', '.join(WORKFLOW_STORAGE_VALUES)}")
    return errors


def check_workflow(path, catalog):
    errors = []
    try:
        wf = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        return [f"does not parse: {e}"]
    unknown = set(wf) - WORKFLOW_KEYS
    if unknown:
        errors.append(f"unknown top-level keys {sorted(unknown)}")
    if not NAME_RE.match(str(wf.get("name", ""))):
        errors.append(f"name {wf.get('name')!r} must be 1-100 letters, numbers, spaces, '.', '_' or '-'")
    description = str(wf.get("description") or "")
    if not 1 <= len(description) <= 160:
        errors.append(f"description is {len(description)} characters; it must be 1-160")
    default_compute = wf.get("compute_type")
    if default_compute not in COMPUTE_TYPES:
        errors.append(f"compute_type {default_compute!r} is not one Swale offers")
    errors += check_env(wf.get("env"), "workflow") + check_task_access(wf, "workflow")
    inputs = wf.get("inputs") or {}
    blocks = wf.get("blocks") or {}
    if wf.get("entry_point", "main") not in blocks:
        errors.append(f"entry_point {wf.get('entry_point', 'main')!r} names no block")
    all_tasks = {}
    for block_name, block in blocks.items():
        errors += check_env(block.get("env"), f"block {block_name!r}")
        for key, task in (block.get("tasks") or {}).items():
            if key in all_tasks:
                errors.append(f"task key {key!r} is used twice")
            all_tasks[key] = (block_name, task)
    for key, (block_name, task) in all_tasks.items():
        where = f"task {key!r}"
        unknown = set(task) - TASK_KEYS
        if unknown:
            errors.append(f"{where}: unknown keys {sorted(unknown)}")
        if not task.get("name"):
            errors.append(f"{where}: has no name")
        errors += check_env(task.get("env"), where)
        block_tasks = blocks[block_name]["tasks"]
        for dep_kind in ("start_on", "terminate_on"):
            for dep in task.get(dep_kind) or []:
                if dep not in block_tasks or dep == key:
                    errors.append(f"{where}: {dep_kind} names {dep!r}, which is not another task of its block")
        compute = task.get("compute_type") or default_compute
        if compute not in COMPUTE_TYPES:
            errors.append(f"{where}: compute_type {compute!r} is not one Swale offers")
        if "if" in task or "for_each" in task:
            control = task.get("if") or task.get("for_each")
            # YAML 1.1 reads the keys true and false as booleans.
            branches = {str(k).lower(): v for k, v in control.items()}
            targets = [branches.get("true"), branches.get("false")] if "if" in task else [control.get("block")]
            for target in filter(None, targets):
                if target not in blocks:
                    errors.append(f"{where}: names block {target!r}, which does not exist")
            for setting in ("outbound_traffic", "workflow_storage"):
                if task.get(setting) is not None:
                    errors.append(f"{where}: an if or for_each task cannot declare {setting}")
            continue
        errors += check_task_access(task, where)
        uses = str(task.get("uses", ""))
        m = re.match(r"^swaleio/([A-Za-z0-9_-]+)@([^\s@/]+)$", uses)
        if not m:
            errors.append(f"{where}: uses {uses!r} must be swaleio/<definition>@<version>")
            continue
        definition = load_definition(catalog, m.group(1), m.group(2))
        if definition is None:
            errors.append(f"{where}: the catalog has no release {m.group(2)!r} of {m.group(1)!r}")
            continue
        declared = definition.get("inputs") or {}
        args = task.get("args") or {}
        for arg in args:
            if arg not in declared:
                errors.append(f"{where}: passes {arg!r}, which {uses} does not declare")
        for name, spec in declared.items():
            spec = spec or {}
            if spec.get("required") and not str(spec.get("default", "")).strip() and name not in args:
                errors.append(f"{where}: does not pass {name!r}, which {uses} requires")
        level = definition["_compute"]
        if level == "GPU required" and compute not in GPU_TYPES:
            errors.append(f"{where}: {uses} needs a GPU but runs on {compute}")
        if level == "CPU" and compute in GPU_TYPES:
            errors.append(f"{where}: {uses} runs on the CPU but holds {compute}")
    for expr in EXPR_RE.findall(path.read_text(encoding="utf-8")):
        for ref in re.findall(r"\binputs\.([A-Za-z0-9_-]+)", expr):
            if ref not in inputs:
                errors.append(f"expression {expr!r} reads undeclared input {ref!r}")
        for ref in re.findall(r"\btasks\.([A-Za-z0-9_-]+)\.", expr):
            if ref not in all_tasks:
                errors.append(f"expression {expr!r} reads unknown task {ref!r}")
    for option, value in SPLIT_OPTION_RE.findall(path.read_text(encoding="utf-8")):
        errors.append(f"passes {value} to {option} as an argument of its own; write \"{option}={value}\" "
                      "so a value starting with a dash is not read as another option")
    own = path.parent.name
    for ref in sorted(set(REPO_PATH_RE.findall(path.read_text(encoding="utf-8")))):
        if not ref.startswith(f"workflows/{own}/"):
            errors.append(f"reads {ref}, outside its own directory workflows/{own}")
        elif "{" not in ref and not (path.parent.parent.parent / ref).exists():
            errors.append(f"reads {ref}, which does not exist")
    return errors


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--catalog", required=True, help="clone of swaleio/task-definitions, with its tags")
    args = p.parse_args()
    root = Path(__file__).resolve().parent.parent
    failures = 0
    workflows = sorted((root / "workflows").glob("*/workflow.yaml"))
    for path in workflows:
        rel = path.relative_to(root)
        for error in check_workflow(path, args.catalog):
            print(f"::error file={rel}::{error}")
            failures += 1
        if not (path.parent / "README.md").is_file():
            print(f"::error file={rel}::{path.parent.relative_to(root)} has no README.md")
            failures += 1
    for script in sorted((root / "workflows").rglob("*.py")):
        try:
            compile(script.read_text(encoding="utf-8"), str(script), "exec")
        except SyntaxError as e:
            print(f"::error file={script.relative_to(root)},line={e.lineno}::{e.msg}")
            failures += 1
    print(f"{len(workflows)} workflow(s) checked, {failures} problem(s).")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
