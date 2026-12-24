// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The gate's mutable ledger: the per-scope review budget behind a
//! reserve/refund interface, plus the per-conversation stall latch — the
//! gate's only shared mutable state, behind one lock.

use std::collections::{HashMap, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};

use parking_lot::Mutex;
use switchyard_protocol::{Request, Role};

use super::BENCH_SESSION_HEADER;

/// Failed consults tolerated per scope before the gate stops consulting;
/// failures refund the budget, so this cap is what bounds a down advisor.
const MAX_FAILED_CONSULTS: u32 = 3;
/// Bounds tracked budget scopes and stall keys; a scope dropped at the bound
/// re-arms like a process restart.
const MAX_TRACKED_SCOPES: usize = 1_024;

/// Review budget scope; resolution and precedence live in [`budget_scope`].
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
pub(super) enum ScopeKey {
    Instance,
    Client(String),
    Session(String),
}

/// Token identifying one in-flight review reservation within a [`ScopeState`].
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) struct ReservationId(u64);

/// Token identifying one provisional stall-checkpoint claim.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct StallLatch(u64);

/// Snapshot of the retirement sequence for one open turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct TurnToken {
    epoch: u64,
}

/// Active turn count and latest retirement watermark for a scope with open turns.
///
/// Entries exist only while `open_turns > 0` and are removed immediately in
/// [`ReviewBudget::end_turn`], so idle or closed scopes retain zero state while every
/// open turn keeps exact per-scope retirement evidence without cross-scope eviction.
#[derive(Default)]
struct OpenScope {
    open_turns: usize,
    retired_epoch: u64,
}

/// Per-scope review ledger.
#[derive(Default)]
struct ScopeState {
    completed_reviews: u32,
    active_reservations: HashSet<ReservationId>,
    failed_consults: u32,
    exhaustion_logged: bool,
}

impl ScopeState {
    fn reviews_exhausted(&self, max_reviews: u32) -> bool {
        (self.completed_reviews as usize).saturating_add(self.active_reservations.len())
            >= max_reviews as usize
    }
}

/// Shared mutable gate state; locked briefly, never across an await.
#[derive(Default)]
struct GateState {
    scopes: HashMap<ScopeKey, ScopeState>,
    open_scopes: HashMap<ScopeKey, OpenScope>,
    stall_fired: HashMap<u64, StallLatch>,
    next_id: u64,
}

/// Per-scope review budget plus the stall checkpoint's per-conversation latch.
pub(super) struct ReviewBudget {
    max_reviews: u32,
    state: Mutex<GateState>,
}

impl ReviewBudget {
    /// A fresh ledger allowing `max_reviews` reviews per scope.
    pub(super) fn new(max_reviews: u32) -> Self {
        Self {
            max_reviews,
            state: Mutex::new(GateState::default()),
        }
    }

    fn alloc_id(state: &mut GateState) -> u64 {
        state.next_id = state.next_id.saturating_add(1);
        state.next_id
    }

    fn has_retired_since(state: &GateState, scope: &ScopeKey, token: TurnToken) -> bool {
        state
            .open_scopes
            .get(scope)
            .is_some_and(|entry| entry.retired_epoch > token.epoch)
    }

    /// Whether the scope's budget or failure cap is spent; logs once per scope.
    pub(super) fn check_exhausted(&self, scope: &ScopeKey) -> bool {
        let mut state = self.state.lock();
        let Some(entry) = state.scopes.get_mut(scope) else {
            return false;
        };
        let exhausted = entry.reviews_exhausted(self.max_reviews)
            || entry.failed_consults >= MAX_FAILED_CONSULTS;
        if exhausted && !entry.exhaustion_logged {
            entry.exhaustion_logged = true;
            tracing::info!(
                target: "libsy",
                scope = ?scope,
                "advisor gate: review budget spent; passing through"
            );
        }
        exhausted
    }

    /// Registers an open turn for `scope` so its per-scope retirement watermark is
    /// retained until [`Self::end_turn`] runs.
    pub(super) fn begin_turn(&self, scope: &ScopeKey) -> Option<TurnToken> {
        if *scope == ScopeKey::Instance {
            return None;
        }
        let mut state = self.state.lock();
        let epoch = state.next_id;
        let entry = state.open_scopes.entry(scope.clone()).or_default();
        entry.open_turns = entry.open_turns.saturating_add(1);
        Some(TurnToken { epoch })
    }

    /// Releases open-turn tracking, retiring `scope` first when `retire_final` is true
    /// and no later finalization has superseded `token`.
    pub(super) fn end_turn(&self, scope: &ScopeKey, token: Option<TurnToken>, retire_final: bool) {
        let Some(token) = token else {
            return;
        };
        let mut state = self.state.lock();
        if retire_final && !Self::has_retired_since(&state, scope, token) {
            state.scopes.remove(scope);
            let epoch = Self::alloc_id(&mut state);
            if let Some(entry) = state.open_scopes.get_mut(scope) {
                entry.retired_epoch = epoch;
            }
        }
        if let Some(entry) = state.open_scopes.get_mut(scope) {
            entry.open_turns = entry.open_turns.saturating_sub(1);
            if entry.open_turns == 0 {
                state.open_scopes.remove(scope);
            }
        }
    }

    /// Reserves a review until the consult completes, fails, or is cancelled.
    pub(super) fn try_reserve_for_turn(
        &self,
        scope: &ScopeKey,
        token: Option<TurnToken>,
    ) -> Option<ReservationId> {
        let mut state = self.state.lock();
        if let Some(token) = token
            && Self::has_retired_since(&state, scope, token)
        {
            return None;
        }

        Self::ensure_scope_capacity(&mut state, scope);
        let max_reviews = self.max_reviews;
        let entry = state.scopes.entry(scope.clone()).or_default();
        if entry.reviews_exhausted(max_reviews) || entry.failed_consults >= MAX_FAILED_CONSULTS {
            return None;
        }
        let ticket = ReservationId(Self::alloc_id(&mut state));
        let entry = state.scopes.get_mut(scope)?;
        entry.active_reservations.insert(ticket);
        Some(ticket)
    }

    #[cfg(test)]
    pub(super) fn try_reserve(&self, scope: &ScopeKey) -> Option<ReservationId> {
        self.try_reserve_for_turn(scope, None)
    }

    fn ensure_scope_capacity(state: &mut GateState, scope: &ScopeKey) {
        if state.scopes.len() < MAX_TRACKED_SCOPES || state.scopes.contains_key(scope) {
            return;
        }
        let evict = state
            .scopes
            .iter()
            .find(|(key, entry)| {
                **key != ScopeKey::Instance && entry.active_reservations.is_empty()
            })
            .or_else(|| {
                state
                    .scopes
                    .iter()
                    .find(|(key, _)| **key != ScopeKey::Instance)
            })
            .map(|(key, _)| key.clone());
        if let Some(key) = evict {
            state.scopes.remove(&key);
        }
    }

    /// Commits an active reservation after an actionable verdict (`APPROVE` or `REDO`).
    pub(super) fn complete_review(&self, scope: &ScopeKey, ticket: ReservationId) {
        let mut state = self.state.lock();
        if let Some(entry) = state.scopes.get_mut(scope)
            && entry.active_reservations.remove(&ticket)
        {
            entry.completed_reviews = entry.completed_reviews.saturating_add(1);
        }
    }

    /// Releases an uncompleted reservation when the caller drops or cancels the stream.
    pub(super) fn cancel_reservation(&self, scope: &ScopeKey, ticket: ReservationId) {
        let mut state = self.state.lock();
        if let Some(entry) = state.scopes.get_mut(scope) {
            entry.active_reservations.remove(&ticket);
        }
    }

    /// Refunds a reserved review after a provider failure and counts toward the failure cap.
    pub(super) fn refund_failure(&self, scope: &ScopeKey, ticket: ReservationId) {
        let mut state = self.state.lock();
        if let Some(entry) = state.scopes.get_mut(scope)
            && entry.active_reservations.remove(&ticket)
        {
            entry.failed_consults = entry.failed_consults.saturating_add(1);
        }
    }

    #[cfg(test)]
    pub(super) fn evict_scope(&self, scope: &ScopeKey) {
        if *scope == ScopeKey::Instance {
            return;
        }
        let mut state = self.state.lock();
        state.scopes.remove(scope);
        let epoch = Self::alloc_id(&mut state);
        if let Some(entry) = state.open_scopes.get_mut(scope) {
            entry.retired_epoch = epoch;
        }
    }

    /// Atomically latches the stall checkpoint for a conversation key; returns
    /// a [`StallLatch`] token only to the call that claimed the latch.
    pub(super) fn try_mark_stall_fired(&self, key: u64) -> Option<StallLatch> {
        let mut state = self.state.lock();
        if state.stall_fired.contains_key(&key) {
            return None;
        }
        if state.stall_fired.len() >= MAX_TRACKED_SCOPES {
            let drop = state.stall_fired.keys().next().copied();
            if let Some(evicted) = drop {
                state.stall_fired.remove(&evicted);
            }
        }
        let latch = StallLatch(Self::alloc_id(&mut state));
        state.stall_fired.insert(key, latch);
        Some(latch)
    }

    /// Re-arms the stall checkpoint when `latch` still owns `key`, without
    /// clearing a replacement latch claimed after capacity eviction.
    pub(super) fn clear_stall_fired(&self, key: u64, latch: StallLatch) {
        let mut state = self.state.lock();
        if state.stall_fired.get(&key) == Some(&latch) {
            state.stall_fired.remove(&key);
        }
    }
}

/// Resolves the review budget scope: the benchmark harness header, then the
/// host-resolved session id, then one shared instance scope.
pub(super) fn budget_scope(request: &Request) -> ScopeKey {
    let metadata = request.metadata.as_ref();
    if let Some(value) = metadata
        .and_then(|metadata| metadata.http_headers.as_ref())
        .and_then(|headers| headers.get(BENCH_SESSION_HEADER))
        .and_then(|value| value.to_str().ok())
        && !value.is_empty()
    {
        return ScopeKey::Client(value.to_string());
    }
    if let Some(id) = metadata.and_then(|metadata| metadata.session_id.as_deref())
        && !id.is_empty()
    {
        return ScopeKey::Session(id.to_string());
    }
    ScopeKey::Instance
}

/// Latches the stall checkpoint per conversation: hash of the first user
/// message's text, which is constant across a session's turns.
pub(super) fn stall_key(request: &Request) -> u64 {
    let text = request
        .llm_request
        .messages
        .iter()
        .find(|message| message.role == Role::User)
        .and_then(|message| message.text_content("\n"))
        .unwrap_or_default();
    let mut hasher = DefaultHasher::new();
    text.hash(&mut hasher);
    hasher.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scope() -> ScopeKey {
        ScopeKey::Session("s1".to_string())
    }

    #[test]
    fn reserving_spends_the_budget() {
        let budget = ReviewBudget::new(1);
        assert!(!budget.check_exhausted(&scope()));
        let ticket = budget.try_reserve(&scope()).expect("reserved");
        assert!(budget.check_exhausted(&scope()));
        assert!(budget.try_reserve(&scope()).is_none());
        budget.complete_review(&scope(), ticket);
        assert!(budget.check_exhausted(&scope()));
        assert!(budget.try_reserve(&scope()).is_none());
    }

    #[test]
    fn a_refund_reopens_the_budget_until_the_failure_cap() {
        let budget = ReviewBudget::new(1);
        for _ in 0..MAX_FAILED_CONSULTS {
            let ticket = budget.try_reserve(&scope()).expect("reserved");
            budget.refund_failure(&scope(), ticket);
        }
        assert!(budget.check_exhausted(&scope()));
        assert!(budget.try_reserve(&scope()).is_none());
    }

    #[test]
    fn eviction_rearms_a_session_scope_but_never_the_instance() {
        let budget = ReviewBudget::new(1);
        assert!(budget.try_reserve(&scope()).is_some());
        budget.evict_scope(&scope());
        assert!(budget.try_reserve(&scope()).is_some());

        assert!(budget.try_reserve(&ScopeKey::Instance).is_some());
        budget.evict_scope(&ScopeKey::Instance);
        assert!(budget.try_reserve(&ScopeKey::Instance).is_none());
    }

    #[test]
    fn late_refund_from_evicted_generation_cannot_reopen_reused_scope() {
        let budget = ReviewBudget::new(1);
        let stale_ticket = budget
            .try_reserve(&scope())
            .expect("first generation reserved");
        budget.evict_scope(&scope());

        let fresh_ticket = budget.try_reserve(&scope()).expect("reused scope reserved");
        budget.complete_review(&scope(), fresh_ticket);
        assert!(budget.check_exhausted(&scope()));

        budget.refund_failure(&scope(), stale_ticket);
        assert!(budget.check_exhausted(&scope()));
        assert!(budget.try_reserve(&scope()).is_none());
    }

    #[test]
    fn non_consulting_final_turn_does_not_evict_peers_at_capacity() {
        let budget = ReviewBudget::new(1);
        for idx in 0..MAX_TRACKED_SCOPES {
            let peer = ScopeKey::Session(format!("peer-{idx}"));
            let ticket = budget.try_reserve(&peer).expect("peer reserved");
            budget.complete_review(&peer, ticket);
        }

        let untracked = ScopeKey::Session("untracked-final".to_string());
        let token = budget.begin_turn(&untracked);
        budget.end_turn(&untracked, token, true);

        for idx in 0..MAX_TRACKED_SCOPES {
            let peer = ScopeKey::Session(format!("peer-{idx}"));
            assert!(
                budget.check_exhausted(&peer),
                "peer-{idx} must retain its spent budget"
            );
        }
    }

    #[test]
    fn stale_turns_after_retirement_create_no_unowned_ledger() {
        let budget = ReviewBudget::new(1);
        let s = scope();

        let seed = budget.try_reserve(&s).expect("seed");
        budget.cancel_reservation(&s, seed);
        let t_old = budget.begin_turn(&s);
        let f1 = budget.begin_turn(&s);
        let f2 = budget.begin_turn(&s);

        budget.end_turn(&s, f2, true);

        assert!(budget.try_reserve_for_turn(&s, t_old).is_none());
        budget.end_turn(&s, t_old, false);
        assert!(budget.try_reserve_for_turn(&s, f1).is_none());
        budget.end_turn(&s, f1, true);

        assert!(!budget.check_exhausted(&s));
        assert!(budget.try_reserve(&s).is_some());
    }

    #[test]
    fn capacity_rearm_and_unrelated_retirement_churn_preserve_exact_per_scope_fencing() {
        let budget = ReviewBudget::new(1);
        let s = scope();

        let seed = budget.try_reserve(&s).expect("seed");
        budget.complete_review(&s, seed);
        let f_close = budget.begin_turn(&s);

        let mut held = Vec::new();
        for idx in 0..(MAX_TRACKED_SCOPES - 1) {
            let peer = ScopeKey::Session(format!("active-peer-{idx}"));
            held.push((peer.clone(), budget.try_reserve(&peer).expect("peer")));
        }
        let overflow_peer = ScopeKey::Session("overflow-peer".to_string());
        let overflow_t = budget.try_reserve(&overflow_peer).expect("overflow");
        budget.cancel_reservation(&overflow_peer, overflow_t);
        for (peer, t) in held {
            budget.cancel_reservation(&peer, t);
        }

        let sibling_rearmed = budget.try_reserve(&s).expect("sibling rearmed");
        budget.complete_review(&s, sibling_rearmed);
        assert!(budget.check_exhausted(&s));

        budget.end_turn(&s, f_close, true);
        assert!(!budget.check_exhausted(&s));

        // 1. Stale ordinary + final turns on `s2` remain fenced across 2,048 unrelated
        //    retirements because open `TurnToken`s pin `s2`'s retirement watermark.
        // 2. Simultaneously, a never-retired scope `s_never` can reserve on its final turn
        //    AND retire its ledger cleanly despite the same 2,048 unrelated retirements.
        let s2 = ScopeKey::Session("s2".to_string());
        let s_never = ScopeKey::Session("s-never".to_string());
        let s_never_seed = budget.try_reserve(&s_never).expect("s_never seed");
        budget.cancel_reservation(&s_never, s_never_seed);

        let t_old = budget.begin_turn(&s2);
        let f1 = budget.begin_turn(&s2);
        let f2 = budget.begin_turn(&s2);
        let f_never = budget.begin_turn(&s_never);

        budget.end_turn(&s2, f2, true);
        let s2_succ = budget.try_reserve(&s2).expect("s2 successor");
        budget.complete_review(&s2, s2_succ);

        for idx in 0..(MAX_TRACKED_SCOPES * 2) {
            let churn = ScopeKey::Session(format!("churn-{idx}"));
            let cf = budget.begin_turn(&churn);
            budget.end_turn(&churn, cf, true);
        }

        assert!(budget.try_reserve_for_turn(&s2, t_old).is_none());
        budget.end_turn(&s2, t_old, false);
        assert!(budget.try_reserve_for_turn(&s2, f1).is_none());
        budget.end_turn(&s2, f1, true);
        assert!(budget.check_exhausted(&s2));

        let never_ticket = budget
            .try_reserve_for_turn(&s_never, f_never)
            .expect("never-retired final turn must still reserve during unrelated churn");
        budget.complete_review(&s_never, never_ticket);
        budget.end_turn(&s_never, f_never, true);
        assert!(!budget.check_exhausted(&s_never));
        assert!(budget.state.lock().open_scopes.is_empty());
    }

    #[test]
    fn exhaustive_final_interleavings_never_leak_ledgers_or_starve_successor() {
        #[derive(Clone, Copy)]
        enum Outcome {
            SkipReserve,
            Complete,
            Fail,
            Cancel,
        }

        fn valid_schedules() -> Vec<Vec<u8>> {
            let mut out = Vec::new();
            fn dfs(cur: &mut Vec<u8>, mask: u8, out: &mut Vec<Vec<u8>>) {
                if mask == 0b111_1111 {
                    out.push(cur.clone());
                    return;
                }
                for step in 0..7u8 {
                    if (mask & (1 << step)) != 0 {
                        continue;
                    }
                    let prereq_ok = match step {
                        2 => (mask & (1 << 1)) != 0,
                        3 => (mask & (1 << 2)) != 0,
                        5 => (mask & (1 << 4)) != 0,
                        6 => (mask & (1 << 5)) != 0,
                        _ => true,
                    };
                    if prereq_ok {
                        cur.push(step);
                        dfs(cur, mask | (1 << step), out);
                        cur.pop();
                    }
                }
            }
            dfs(&mut Vec::new(), 0, &mut out);
            out
        }

        let schedules = valid_schedules();
        assert_eq!(schedules.len(), 140);
        let outcomes = [
            Outcome::SkipReserve,
            Outcome::Complete,
            Outcome::Fail,
            Outcome::Cancel,
        ];

        for t_out in outcomes {
            for f1_out in outcomes {
                for f2_out in outcomes {
                    for sched in &schedules {
                        let budget = ReviewBudget::new(1);
                        let s = scope();
                        let mut f1_tok: Option<TurnToken> = None;
                        let mut f2_tok: Option<TurnToken> = None;

                        let act = |out: Outcome, tok: Option<TurnToken>| {
                            if matches!(out, Outcome::SkipReserve) {
                                return;
                            }
                            if let Some(ticket) = budget.try_reserve_for_turn(&s, tok) {
                                match out {
                                    Outcome::SkipReserve => {}
                                    Outcome::Complete => budget.complete_review(&s, ticket),
                                    Outcome::Fail => budget.refund_failure(&s, ticket),
                                    Outcome::Cancel => budget.cancel_reservation(&s, ticket),
                                }
                            }
                        };

                        for &step in sched {
                            match step {
                                0 => {
                                    let tok = budget.begin_turn(&s);
                                    act(t_out, tok);
                                    budget.end_turn(&s, tok, false);
                                }
                                1 => f1_tok = budget.begin_turn(&s),
                                2 => act(f1_out, f1_tok),
                                3 => budget.end_turn(&s, f1_tok.take(), true),
                                4 => f2_tok = budget.begin_turn(&s),
                                5 => act(f2_out, f2_tok),
                                6 => budget.end_turn(&s, f2_tok.take(), true),
                                _ => unreachable!(),
                            }
                        }

                        let pos = |target: u8| sched.iter().position(|&x| x == target).unwrap_or(0);
                        let (pos_t, pos_f1_beg, pos_f1_end, pos_f2_beg, pos_f2_end) =
                            (pos(0), pos(1), pos(3), pos(4), pos(6));

                        if pos_t < pos_f1_end.min(pos_f2_end) {
                            assert!(
                                !budget.check_exhausted(&s),
                                "successor starved on schedule {sched:?}"
                            );
                            assert!(
                                budget.try_reserve(&s).is_some(),
                                "successor failed to reserve on schedule {sched:?}"
                            );
                        } else if matches!(t_out, Outcome::Complete)
                            && ((pos_f1_end < pos_t
                                && pos_f2_beg < pos_f1_end
                                && pos_t < pos_f2_end)
                                || (pos_f2_end < pos_t
                                    && pos_f1_beg < pos_f2_end
                                    && pos_t < pos_f1_end))
                        {
                            assert!(
                                budget.check_exhausted(&s),
                                "delayed final wiped successor ledger on schedule {sched:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn the_stall_latch_admits_one_caller_per_key() {
        let budget = ReviewBudget::new(1);
        assert!(budget.try_mark_stall_fired(7).is_some());
        assert!(budget.try_mark_stall_fired(7).is_none());
        assert!(budget.try_mark_stall_fired(8).is_some());
    }

    #[test]
    fn clearing_the_stall_latch_readmits_the_key_only_for_matching_token() {
        let budget = ReviewBudget::new(1);
        let first = budget.try_mark_stall_fired(7).expect("claimed");
        budget.evict_scope(&scope());
        budget.clear_stall_fired(7, first);
        let replacement = budget.try_mark_stall_fired(7).expect("re-armed");
        assert!(budget.try_mark_stall_fired(7).is_none());

        budget.clear_stall_fired(7, first);
        assert!(budget.try_mark_stall_fired(7).is_none());
        budget.clear_stall_fired(7, replacement);
        assert!(budget.try_mark_stall_fired(7).is_some());
    }

    #[test]
    fn over_bound_open_scopes_preserve_pinned_watermarks_and_isolated_tasks() {
        let budget = ReviewBudget::new(1);
        let s = ScopeKey::Session("target".into());

        let old_final = budget.begin_turn(&s);
        let close_final = budget.begin_turn(&s);
        budget.end_turn(&s, close_final, true);

        let succ = budget.begin_turn(&s);
        let succ_ticket = budget
            .try_reserve_for_turn(&s, succ)
            .expect("successor must reserve");
        budget.complete_review(&s, succ_ticket);
        budget.end_turn(&s, succ, false);

        let mut held = Vec::new();
        for idx in 0..MAX_TRACKED_SCOPES + 8 {
            let peer = ScopeKey::Session(format!("peer-{idx}"));
            let open = budget.begin_turn(&peer);
            let fin = budget.begin_turn(&peer);
            budget.end_turn(&peer, fin, true);
            held.push((peer, open));
        }

        let extra = ScopeKey::Session("isolated-extra".into());
        let extra_turn = budget.begin_turn(&extra);
        let extra_ticket = budget
            .try_reserve_for_turn(&extra, extra_turn)
            .expect("unrelated scope must not be suppressed by peer retirements");
        budget.complete_review(&extra, extra_ticket);
        budget.end_turn(&extra, extra_turn, true);
        assert!(!budget.state.lock().scopes.contains_key(&extra));

        budget.end_turn(&s, old_final, true);
        assert!(
            budget.try_reserve_for_turn(&s, None).is_none(),
            "successor ledger must survive old turn teardown even past 1,024 open peers"
        );

        for (peer, tok) in held {
            budget.end_turn(&peer, tok, false);
        }
        assert!(
            budget.state.lock().open_scopes.is_empty(),
            "closed open_scopes must shrink back to zero"
        );
    }
}
