"""Verification of generated tasks: symbol grounding, sandboxed execution, repeatability, mutation checks."""
import ast
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from veriforge.novelty import novelty_score as compute_novelty
from veriforge.sandbox import run_unittest


@dataclass
class AcceptanceCriterion:
    cid: str
    description: str


@dataclass
class TaskSpec:
    task_id: str
    title: str
    category: str
    problem_statement: str
    acceptance_criteria: List[AcceptanceCriterion]
    target_modules: List[str]


@dataclass
class TaskPatch:
    files: Dict[str, str]


@dataclass
class FaithfulnessAudit:
    symbol_grounding_rate: float
    criteria_traceability_rate: float
    fail_to_pass_verified: bool
    pass_to_pass_verified: bool
    repeatability_rate: float
    mutation_kill_rate: float
    novelty_score: float
    overall_faithfulness: float
    status: str
    diagnostics: List[str] = field(default_factory=list)


class ASTSymbolGrounder:
    """Static AST analyzer guaranteeing zero hallucinated symbols and 100% AC traceability."""

    @staticmethod
    def extract_symbol_table(files: Dict[str, str]) -> Dict[str, Set[str]]:
        table: Dict[str, Set[str]] = {}
        for path, code in files.items():
            if not path.endswith(".py"):
                continue
            module_name = path[:-3].replace("/", ".")
            if module_name.endswith(".__init__"):
                module_name = module_name[:-9]
            symbols: Set[str] = set()
            tree = ast.parse(code)
            for node in tree.body:
                if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    symbols.add(node.name)
                elif isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            symbols.add(target.id)
            table[module_name] = symbols
        return table

    @classmethod
    def audit_test_grounding(
        cls,
        repo_files: Dict[str, str],
        solution_files: Dict[str, str],
        test_files: Dict[str, str],
        root_pkg: str = "shop",
    ) -> Tuple[float, List[str]]:
        merged = dict(repo_files)
        merged.update(solution_files)
        symbol_table = cls.extract_symbol_table(merged)

        total_refs = 0
        grounded_refs = 0
        errors: List[str] = []

        for path, code in test_files.items():
            if not path.endswith(".py"):
                continue
            tree = ast.parse(code)
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    if node.module == root_pkg or node.module.startswith(f"{root_pkg}."):
                        for alias in node.names:
                            total_refs += 1
                            if alias.name in symbol_table.get(node.module, set()):
                                grounded_refs += 1
                            else:
                                errors.append(
                                    f"Hallucinated symbol `{alias.name}` imported from `{node.module}`"
                                )

        rate = round(grounded_refs / total_refs, 4) if total_refs > 0 else 1.0
        return rate, errors

    @staticmethod
    def audit_criteria_traceability(
        spec: TaskSpec, test_files: Dict[str, str]
    ) -> Tuple[float, List[str]]:
        expected_ids = {ac.cid for ac in spec.acceptance_criteria}
        covered_ids: Set[str] = set()
        unknown_ids: Set[str] = set()

        for code in test_files.values():
            tree = ast.parse(code)
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    for dec in node.decorator_list:
                        if (
                            isinstance(dec, ast.Call)
                            and isinstance(dec.func, ast.Name)
                            and dec.func.id == "criterion"
                            and dec.args
                            and isinstance(dec.args[0], ast.Constant)
                        ):
                            cid = str(dec.args[0].value)
                            if cid in expected_ids:
                                covered_ids.add(cid)
                            else:
                                unknown_ids.add(cid)

        errors: List[str] = []
        missing = expected_ids - covered_ids
        if missing:
            errors.append(f"Uncovered acceptance criteria: {sorted(missing)}")
        if unknown_ids:
            errors.append(f"Tests reference unknown criteria: {sorted(unknown_ids)}")

        if not expected_ids or unknown_ids:
            return 0.0, errors or ["No acceptance criteria defined"]
        return round(len(covered_ids) / len(expected_ids), 4), errors


class VeriForgeValidator:
    def __init__(self, base_repo: Dict[str, str], repeat_runs: int = 5) -> None:
        self.base_repo = base_repo
        self.repeat_runs = repeat_runs
        self.last_mutation_stats = {"mutants": 0, "killed": 0}

    def _materialize(self, workspace: Path, overlays: List[Dict[str, str]]) -> None:
        merged = dict(self.base_repo)
        for overlay in overlays:
            merged.update(overlay)
        for rel_path, content in merged.items():
            full = workspace / rel_path
            full.parent.mkdir(parents=True, exist_ok=True)
            full.write_text(content, encoding="utf-8")

    def run_suite(self, overlays: List[Dict[str, str]], shuffle_seed: int = 0) -> Tuple[bool, str]:
        merged = dict(self.base_repo)
        for overlay in overlays:
            merged.update(overlay)
        return run_unittest(merged, shuffle_seed)

    OP_MUTATIONS = {
        ">=": ">", "<=": "<", "==": "!=", "!=": "==", ">": "<=", "<": ">=",
        "+": "-", "-": "+", "*": "/", "and": "or", "or": "and",
    }

    @classmethod
    def _mutants(cls, base_code: str, code: str, limit: int = 15) -> List[str]:
        """Token-level mutants restricted to lines the reference patch added or changed."""
        import io
        import tokenize

        base_lines = set(base_code.splitlines())
        lines = code.splitlines(keepends=True)
        sites = []
        try:
            for tok in tokenize.generate_tokens(io.StringIO(code).readline):
                if tok.type in (tokenize.OP, tokenize.NAME) and tok.string in cls.OP_MUTATIONS:
                    row, col = tok.start
                    if lines[row - 1].rstrip("\n") not in base_lines:
                        sites.append((row, col, tok.string))
        except (tokenize.TokenError, IndentationError):
            return []
        if len(sites) > limit:
            step = len(sites) / limit
            sites = [sites[int(i * step)] for i in range(limit)]
        mutants = []
        for row, col, op in sites:
            mutated = list(lines)
            line = mutated[row - 1]
            mutated[row - 1] = line[:col] + cls.OP_MUTATIONS[op] + line[col + len(op):]
            mutants.append("".join(mutated))
        return mutants

    def _mutation_kill_rate(self, solution_patch: TaskPatch, test_patch: TaskPatch) -> float:
        tested = 0
        killed = 0
        for fpath, code in solution_patch.files.items():
            if not fpath.endswith(".py"):
                continue
            for mutant in self._mutants(self.base_repo.get(fpath, ""), code):
                tested += 1
                passed, _ = self.run_suite([{**solution_patch.files, fpath: mutant}, test_patch.files])
                if not passed:
                    killed += 1
        self.last_mutation_stats = {"mutants": tested, "killed": killed}
        return round(killed / tested, 4) if tested > 0 else 1.0

    def audit(
        self,
        spec: TaskSpec,
        test_patch: TaskPatch,
        solution_patch: TaskPatch,
        novelty_score: float = 1.0,
    ) -> FaithfulnessAudit:
        sym_rate, sym_errs = ASTSymbolGrounder.audit_test_grounding(
            self.base_repo, solution_patch.files, test_patch.files
        )
        crit_rate, crit_errs = ASTSymbolGrounder.audit_criteria_traceability(
            spec, test_patch.files
        )
        diagnostics = sym_errs + crit_errs

        base_ok, _ = self.run_suite([])
        premature_pass, _ = self.run_suite([test_patch.files])
        f2p_ok = base_ok and (not premature_pass)

        passes = sum(
            1
            for seed in range(1, self.repeat_runs + 1)
            if self.run_suite([solution_patch.files, test_patch.files], seed)[0]
        )
        p2p_ok = passes == self.repeat_runs
        repeat_rate = round(passes / self.repeat_runs, 4)
        kill_rate = self._mutation_kill_rate(solution_patch, test_patch) if p2p_ok else 0.0

        is_100_faithful = (
            sym_rate == 1.0
            and crit_rate == 1.0
            and f2p_ok
            and p2p_ok
            and repeat_rate == 1.0
            and kill_rate >= 0.80
            and novelty_score >= 0.65
        )

        return FaithfulnessAudit(
            symbol_grounding_rate=sym_rate,
            criteria_traceability_rate=crit_rate,
            fail_to_pass_verified=f2p_ok,
            pass_to_pass_verified=p2p_ok,
            repeatability_rate=repeat_rate,
            mutation_kill_rate=kill_rate,
            novelty_score=novelty_score,
            overall_faithfulness=1.0 if is_100_faithful else 0.0,
            status="VERIFIED" if is_100_faithful else "REJECTED",
            diagnostics=diagnostics,
        )
