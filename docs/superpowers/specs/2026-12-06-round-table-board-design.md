# Round-table board design

The base round-table design (2026-12-06) was never committed to this repo. This file records the sub-board contract (issue #293; board posts seq 354 and 381) and is the place to add the rest of the design later.

## Amendment: sub-boards (#293)

- Storage: `board_boards.parent_board_id BIGINT NULL` (no FK, one level only), index
  `idx_board_boards_parent`. Ref type `board` is added (`{type: board, value: <slug>}`).
- `board_open(parent=<slug>)`: parent must exist (`unknown_board`), be open
  (`board_closed`), the caller an owner/member of it (`not_member`), not itself a
  sub-board (`invalid_params`, one level only) and not the new slug. Parent members are
  not auto-invited.
- `board_post kind=report` on the SUB slug: sub-owner only (`not_owner`), sub has a parent
  (`invalid_params`), both boards open (`board_closed`), caller still owner/member of the
  parent (`not_member`). Writes ONE post on the parent (author = caller, refs + board ref)
  with a normal throttled push, plus a silent copy on the sub-board that acts as an
  anchor. Result is the parent post's `{seq, push_to, coalesced...}`. Parent idempotency
  key is `report:<sub_board_id>:<client key>`; a retry returns the original.
- `board_post kind=brief`: owner-only, never pushes. The anchor of a board is its
  highest-seq `brief` or `report` post.
- Reads: at read cursor 0 a board with an anchor returns the anchor and the posts after it
  (limit applies to those) and advances the cursor to the last one returned.
  `earlier_before_seq` is the anchor seq when older posts were skipped, else null.
  Cursor > 0 or no anchor behaves as before. `ReadResult.sub_boards` lists open subs
  `[{slug, title, owner}]`. `board_read(before_seq=N)` returns up to `limit` posts with
  `seq < N`, oldest first, cursor untouched, plus `earlier_before_seq` for the next page.
- `board_close(slug, summary, report_to_parent=false, what_changed?, refs?, cascade=false)`:
  - `report_to_parent` on a sub-board posts a FINAL report on the parent (same rules as
    `report`) and closes, in one transaction. The parent push is urgent; its line is the
    standard `[board <parent>] report: <summary>` line.
  - Result: the close post `{seq, push_to, coalesced_count, coalesced}` plus
    `parent_report {slug, seq, push_to, coalesced_count, coalesced}` when reporting and
    `cascaded [{slug, seq, push_to, coalesced_count, coalesced}]` when `cascade`. The
    caller runs the push protocol for every list.
  - Closing a board with open sub-boards fails with `open_sub_boards` (`sub_boards`
    lists slugs) unless `cascade=true`, which closes each sub with reason
    `parent closed: <slug>` and normal close pushes to that sub's members.
  - Closing a sub-board leaves the parent untouched.
- Listings: `board_list` rows gain `parent` (slug or null) and `open_sub_boards` (count);
  `board_status` boards gain `parent` and `sub_boards[{slug, title, owner}]`.
