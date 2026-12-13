"""XGrammar implementation of Clairlet's backbone-neutral constraint contract."""

from __future__ import annotations

import json
from typing import Any, Mapping


class XGrammarConstraintEngine:
    """Compile JSON-schema grammars against the selected backbone tokenizer."""

    def __init__(self, tokenizer: Any, *, vocab_size: int, stop_token_ids: list[int]) -> None:
        import xgrammar as xgr

        self.xgr = xgr
        self.vocab_size = int(vocab_size)
        self.stop_token_ids = list(stop_token_ids)
        self.compiler = xgr.GrammarCompiler(
            xgr.TokenizerInfo.from_huggingface(
                tokenizer,
                vocab_size=self.vocab_size,
                stop_token_ids=self.stop_token_ids,
            )
        )

    def compile_json_schema(
        self,
        schema: Mapping[str, Any],
        *,
        object_close: bool = False,
    ) -> Any:
        encoded = json.dumps(schema, sort_keys=True, ensure_ascii=False)
        if not object_close:
            return self.compiler.compile_json_schema(encoded, any_whitespace=False)
        scalar = self.xgr.Grammar.from_json_schema(encoded, any_whitespace=True)
        tail = r'slot_value ::= [ \t\r\n]* root [ \t\r\n]* "}"'
        return self.compiler.compile_grammar(
            f"{scalar}\n{tail}",
            root_rule_name="slot_value",
        )

    def create_session(self, grammar: Any) -> Any:
        return self.xgr.GrammarMatcher(grammar)

    def allocate_token_bitmask(self, batch_size: int, vocab_size: int) -> Any:
        if int(vocab_size) != self.vocab_size:
            raise ValueError("Constraint mask vocabulary does not match tokenizer metadata")
        return self.xgr.allocate_token_bitmask(batch_size, vocab_size)

    def apply_token_bitmask(self, scores: Any, bitmask: Any, rows: list[int]) -> None:
        mask = bitmask[: scores.shape[0]]
        if hasattr(mask, "to"):
            mask = mask.to(scores.device)
        self.xgr.apply_token_bitmask_inplace(
            scores,
            mask,
            indices=rows,
        )
