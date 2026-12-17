"""Moved unchanged out of serve/server.py (file split, cleanup step 5): the end tokens part. `serve.server` imports these names back,
so every caller and test still reaches them as `serve.server.<name>`."""
from __future__ import annotations


from serve.server_parts.base import IM_END


# The end-of-turn texts a reply stops at: Qwen's <|im_end|> / <|endoftext|>, MiniMax-M2's "[e~[".
END_OF_TURN_TEXTS = ("<|im_end|>", "<|endoftext|>", "[e~[")


def end_token_ids(tokenizer) -> set[int]:
    """The ids that end a reply for a tokenizer whose family was not named.

    Qwen's <|im_end|> and <|endoftext|> end a reply only where each is ONE token.  A tokenizer without them (one that
    splits "<|im_end|>" into '<', '|', 'im', '_end', '|', '>') would make every piece of them a stop id: the reply ended in front
    of the first "|", ">", "end", "of", "text" or "im" it wrote, so "Nerazim" came out as "Neraz" (#4576, and a table's first
    "|" in #4137).  Those ids are left out, and the end token the tokenizer names (special_ids "eos") ends the reply instead.
    MiniMax-M2's vocabulary names neither marker: it encodes them as their pieces ('<', '|', 'im', ...), so its own end of
    turn, "[e~[", is what the reply stops at - and without it the reply ran to max tokens."""
    controls = getattr(tokenizer, "control_tokens", None)
    ids: set[int] = set()
    for marker in END_OF_TURN_TEXTS:
        if controls is not None and marker not in controls:
            continue
        got = tokenizer.encode(marker, parse_special=True)
        if len(got) == 1:
            ids.add(int(got[0]))
    if not ids:
        eos = (getattr(tokenizer, "special_ids", None) or {}).get("eos")
        if eos is not None:
            ids.add(int(eos))
    return ids
