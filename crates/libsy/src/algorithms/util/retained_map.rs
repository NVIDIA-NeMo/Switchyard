// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded least-recently-used map for retained per-identity routing state.
//!
//! Shared by [`super::affinity::AffinityRouter`] and
//! [`crate::algorithms::composite::CompositeRouter`] so both retain and evict
//! routing decisions consistently.

use std::collections::HashMap;
use std::num::NonZeroU32;
use std::sync::Arc;

use crate::core::algorithm::RoutingIdentity;

/// Upper bound on retained routing entries per router instance; once reached,
/// admitting a new identity evicts the least-recently-used entry.
pub(crate) const MAX_ASSIGNMENTS: usize = 4096;

/// One-based slot index so `Option<SlotId>` stays 4 bytes via niche optimization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SlotId(NonZeroU32);

impl SlotId {
    fn from_index(index: usize) -> Self {
        let raw = u32::try_from(index)
            .ok()
            .and_then(|value| value.checked_add(1))
            .and_then(NonZeroU32::new)
            .expect("retained map capacity exceeds u32::MAX - 1");
        Self(raw)
    }

    fn index(self) -> usize {
        (self.0.get() - 1) as usize
    }
}

struct Slot<V> {
    key: Arc<RoutingIdentity>,
    value: V,
    prev: Option<SlotId>,
    next: Option<SlotId>,
}

/// Process-local bounded LRU map keyed by [`RoutingIdentity`].
///
/// Backed by a `HashMap` to slot indices and an intrusive doubly-linked slab
/// (`Vec<Option<Slot<V>>>`) with slot reuse, giving `O(1)` lookup, touch,
/// update, removal, and tail eviction with bounded slot storage and no `unsafe`.
pub(crate) struct RetainedMap<V> {
    capacity: usize,
    index: HashMap<Arc<RoutingIdentity>, SlotId>,
    slots: Vec<Option<Slot<V>>>,
    free: Vec<SlotId>,
    head: Option<SlotId>,
    tail: Option<SlotId>,
}

impl<V> Default for RetainedMap<V> {
    fn default() -> Self {
        Self::new(MAX_ASSIGNMENTS)
    }
}

impl<V> RetainedMap<V> {
    /// Creates an empty map bounded to at most `capacity` retained identities.
    pub(crate) fn new(capacity: usize) -> Self {
        assert!(
            u32::try_from(capacity).is_ok_and(|value| value < u32::MAX),
            "retained map capacity exceeds u32::MAX - 1"
        );
        Self {
            capacity,
            index: HashMap::new(),
            slots: Vec::new(),
            free: Vec::new(),
            head: None,
            tail: None,
        }
    }

    /// Number of retained identities currently stored.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.index.len()
    }

    /// Looks up `key` without changing recency order.
    #[cfg(test)]
    pub(crate) fn peek(&self, key: &RoutingIdentity) -> Option<&V> {
        let &id = self.index.get(key)?;
        self.slots[id.index()].as_ref().map(|slot| &slot.value)
    }

    /// Returns the retained value for `key` and marks it most recently used.
    pub(crate) fn get(&mut self, key: &RoutingIdentity) -> Option<&V> {
        let &id = self.index.get(key)?;
        self.move_to_front(id);
        self.slots[id.index()].as_ref().map(|slot| &slot.value)
    }

    /// Inserts or overwrites `key` and marks it most recently used.
    ///
    /// Updating an existing identity never evicts another entry; admitting a
    /// new identity at capacity evicts the least-recently-used entry.
    pub(crate) fn insert(&mut self, key: RoutingIdentity, value: V) -> Option<V> {
        if self.capacity == 0 {
            return None;
        }
        if let Some(&id) = self.index.get(&key) {
            let old = std::mem::replace(&mut self.slot_mut(id).value, value);
            self.move_to_front(id);
            return Some(old);
        }
        self.insert_new(key, value);
        None
    }

    /// Retains `(key, value())` only when `key` is absent, returning whether an
    /// entry was inserted.
    ///
    /// Existing entries are left untouched (neither overwritten nor moved in
    /// recency order), and `value` is not evaluated on a hit. Admitting a new
    /// identity at capacity evicts the least-recently-used entry.
    pub(crate) fn insert_if_absent(
        &mut self,
        key: RoutingIdentity,
        value: impl FnOnce() -> V,
    ) -> bool {
        if self.capacity == 0 || self.index.contains_key(&key) {
            return false;
        }
        self.insert_new(key, value());
        true
    }

    /// Removes `key` if present, returning its retained value.
    pub(crate) fn remove(&mut self, key: &RoutingIdentity) -> Option<V> {
        let id = self.index.remove(key)?;
        Some(self.unlink_and_free(id).value)
    }

    /// Keeps only entries for which `keep` returns `true`, preserving the
    /// relative recency order of surviving entries.
    pub(crate) fn retain<F>(&mut self, mut keep: F)
    where
        F: FnMut(&RoutingIdentity, &V) -> bool,
    {
        let mut cursor = self.head;
        while let Some(id) = cursor {
            let (next, keep_entry) = {
                let slot = self.slot(id);
                (slot.next, keep(&slot.key, &slot.value))
            };
            if !keep_entry {
                let key = Arc::clone(&self.slot(id).key);
                self.index.remove(&key);
                self.unlink_and_free(id);
            }
            cursor = next;
        }
    }

    /// Iterates keys from most-recently-used to least-recently-used.
    #[cfg(test)]
    pub(crate) fn keys(&self) -> Vec<RoutingIdentity> {
        let mut out = Vec::with_capacity(self.index.len());
        let mut cursor = self.head;
        while let Some(id) = cursor {
            let slot = self.slot(id);
            out.push((*slot.key).clone());
            cursor = slot.next;
        }
        out
    }

    fn insert_new(&mut self, key: RoutingIdentity, value: V) {
        if self.index.len() >= self.capacity
            && let Some(victim) = self.tail
        {
            let victim_key = Arc::clone(&self.slot(victim).key);
            self.index.remove(&victim_key);
            self.unlink_and_free(victim);
        }
        let shared_key = Arc::new(key);
        let slot = Slot {
            key: Arc::clone(&shared_key),
            value,
            prev: None,
            next: None,
        };
        let id = if let Some(reused) = self.free.pop() {
            self.slots[reused.index()] = Some(slot);
            reused
        } else {
            let id = SlotId::from_index(self.slots.len());
            self.slots.push(Some(slot));
            id
        };
        self.push_front(id);
        self.index.insert(shared_key, id);
    }

    fn slot(&self, id: SlotId) -> &Slot<V> {
        self.slots[id.index()]
            .as_ref()
            .expect("linked retained-map slot must be occupied")
    }

    fn slot_mut(&mut self, id: SlotId) -> &mut Slot<V> {
        self.slots[id.index()]
            .as_mut()
            .expect("linked retained-map slot must be occupied")
    }

    fn unlink(&mut self, id: SlotId) {
        let (prev, next) = {
            let slot = self.slot(id);
            (slot.prev, slot.next)
        };
        match prev {
            Some(prev_id) => self.slot_mut(prev_id).next = next,
            None => self.head = next,
        }
        match next {
            Some(next_id) => self.slot_mut(next_id).prev = prev,
            None => self.tail = prev,
        }
        let slot = self.slot_mut(id);
        slot.prev = None;
        slot.next = None;
    }

    fn push_front(&mut self, id: SlotId) {
        let old_head = self.head;
        {
            let slot = self.slot_mut(id);
            slot.prev = None;
            slot.next = old_head;
        }
        match old_head {
            Some(head_id) => self.slot_mut(head_id).prev = Some(id),
            None => self.tail = Some(id),
        }
        self.head = Some(id);
    }

    fn move_to_front(&mut self, id: SlotId) {
        if self.head == Some(id) {
            return;
        }
        self.unlink(id);
        self.push_front(id);
    }

    fn unlink_and_free(&mut self, id: SlotId) -> Slot<V> {
        self.unlink(id);
        let removed = self.slots[id.index()]
            .take()
            .expect("freed retained-map slot must be occupied");
        self.free.push(id);
        removed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn session(id: usize) -> RoutingIdentity {
        RoutingIdentity::Session(format!("s-{id}"))
    }

    fn key_labels(keys: &[RoutingIdentity]) -> Vec<String> {
        keys.iter()
            .map(|key| match key {
                RoutingIdentity::Session(id) => id.clone(),
                RoutingIdentity::Subagent { session, agent } => format!("{session}/{agent}"),
            })
            .collect()
    }

    fn assert_invariants<V>(map: &RetainedMap<V>) {
        assert!(map.len() <= map.capacity);
        assert!(map.slots.len() <= map.capacity);
        assert_eq!(map.len() + map.free.len(), map.slots.len());

        // Forward walk matches reverse walk and exact live count.
        let mut forward = Vec::new();
        let mut cursor = map.head;
        let mut prev = None;
        while let Some(id) = cursor {
            let slot = map.slot(id);
            assert_eq!(slot.prev, prev);
            assert_eq!(map.index.get(&slot.key), Some(&id));
            forward.push(id);
            prev = Some(id);
            cursor = slot.next;
        }
        assert_eq!(prev, map.tail);
        assert_eq!(forward.len(), map.len());
    }

    #[test]
    fn zero_capacity_is_a_noop() {
        let mut map = RetainedMap::new(0);
        assert_eq!(map.insert(session(1), 10), None);
        assert!(!map.insert_if_absent(session(2), || 20));
        assert_eq!(map.get(&session(1)), None);
        assert_eq!(map.len(), 0);
        assert_invariants(&map);
    }

    #[test]
    fn capacity_one_handles_update_evict_and_remove() {
        let mut map = RetainedMap::new(1);
        assert_eq!(map.insert(session(1), 1), None);
        assert_eq!(map.insert(session(1), 2), Some(1));
        assert_eq!(map.get(&session(1)), Some(&2));
        assert!(!map.insert_if_absent(session(1), || 99));
        assert_eq!(map.peek(&session(1)), Some(&2));

        // New key evicts the sole existing entry and reuses its slot.
        assert_eq!(map.insert(session(2), 3), None);
        assert_eq!(map.peek(&session(1)), None);
        assert_eq!(map.get(&session(2)), Some(&3));
        assert_eq!(map.slots.len(), 1);

        assert_eq!(map.remove(&session(2)), Some(3));
        assert_eq!(map.len(), 0);
        assert_invariants(&map);
    }

    #[test]
    fn get_and_update_protect_active_entries_from_eviction() {
        let mut map = RetainedMap::new(3);
        map.insert(session(1), "a");
        map.insert(session(2), "b");
        map.insert(session(3), "c");
        // Access s-1 so s-2 becomes the least-recently-used entry.
        assert_eq!(map.get(&session(1)), Some(&"a"));
        // Insert s-4: s-2 must be evicted, s-1 and s-3 survive.
        map.insert(session(4), "d");
        assert_eq!(
            key_labels(&map.keys()),
            key_labels(&[session(4), session(1), session(3)])
        );
        assert_eq!(map.peek(&session(2)), None);
        assert_invariants(&map);
    }

    #[test]
    fn insert_if_absent_does_not_overwrite_or_refresh_recency() {
        let mut map = RetainedMap::new(2);
        assert!(map.insert_if_absent(session(1), || "first"));
        assert!(map.insert_if_absent(session(2), || "second"));
        // Existing s-1 stays oldest, keeps its original value, and skips evaluation.
        let mut evaluated = false;
        assert!(!map.insert_if_absent(session(1), || {
            evaluated = true;
            "ignored"
        }));
        assert!(!evaluated);
        assert_eq!(map.peek(&session(1)), Some(&"first"));
        assert_eq!(
            key_labels(&map.keys()),
            key_labels(&[session(2), session(1)])
        );

        // Admitting s-3 evicts s-1 because insert_if_absent did not touch it.
        assert!(map.insert_if_absent(session(3), || "third"));
        assert_eq!(
            key_labels(&map.keys()),
            key_labels(&[session(3), session(2)])
        );
        assert_invariants(&map);
    }

    #[test]
    fn retain_removes_matching_entries_preserving_recency_order() {
        let mut map = RetainedMap::new(5);
        for id in 0..5 {
            map.insert(session(id), id);
        }
        // Order: 4, 3, 2, 1, 0. Remove head (4), middle (2), and tail (0).
        map.retain(|_, v| v % 2 == 1);
        assert_eq!(
            key_labels(&map.keys()),
            key_labels(&[session(3), session(1)])
        );
        assert_invariants(&map);

        // Freed slots are reused without growing backing slab beyond capacity.
        for id in 10..20 {
            map.insert(session(id), id);
        }
        assert_eq!(map.len(), 5);
        assert_eq!(map.slots.len(), 5);
        assert_invariants(&map);
    }

    /// Naive reference LRU (`Vec` ordered MRU-first) for differential testing.
    struct RefLru {
        cap: usize,
        entries: Vec<(RoutingIdentity, u32)>,
    }

    impl RefLru {
        fn new(cap: usize) -> Self {
            Self {
                cap,
                entries: Vec::new(),
            }
        }

        fn get(&mut self, key: &RoutingIdentity) -> Option<u32> {
            let pos = self.entries.iter().position(|(k, _)| k == key)?;
            let item = self.entries.remove(pos);
            let val = item.1;
            self.entries.insert(0, item);
            Some(val)
        }

        fn insert(&mut self, key: RoutingIdentity, val: u32) -> Option<u32> {
            if let Some(pos) = self.entries.iter().position(|(k, _)| k == &key) {
                let (_, old) = self.entries.remove(pos);
                self.entries.insert(0, (key, val));
                return Some(old);
            }
            if self.entries.len() >= self.cap {
                self.entries.pop();
            }
            self.entries.insert(0, (key, val));
            None
        }

        fn insert_if_absent(&mut self, key: RoutingIdentity, val: u32) -> bool {
            if self.entries.iter().any(|(k, _)| k == &key) {
                return false;
            }
            if self.entries.len() >= self.cap {
                self.entries.pop();
            }
            self.entries.insert(0, (key, val));
            true
        }

        fn remove(&mut self, key: &RoutingIdentity) -> Option<u32> {
            let pos = self.entries.iter().position(|(k, _)| k == key)?;
            Some(self.entries.remove(pos).1)
        }

        fn retain(&mut self, parity: u32) {
            self.entries.retain(|(_, v)| v % 2 == parity);
        }

        fn keys(&self) -> Vec<RoutingIdentity> {
            self.entries.iter().map(|(k, _)| k.clone()).collect()
        }
    }

    #[test]
    fn matches_naive_lru_reference_across_randomized_operations() {
        let mut seed: u64 = 0x5EED_1407_CAFE_BABE;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        for cap in [1, 2, 4, 8, 16] {
            let key_space = cap * 3;
            let mut dut = RetainedMap::new(cap);
            let mut oracle = RefLru::new(cap);

            for step in 0..1000u32 {
                let key = session((next_u64() as usize) % key_space);
                match next_u64() % 10 {
                    0..=2 => assert_eq!(dut.get(&key).copied(), oracle.get(&key)),
                    3..=4 => assert_eq!(dut.insert(key.clone(), step), oracle.insert(key, step)),
                    5..=6 => assert_eq!(
                        dut.insert_if_absent(key.clone(), || step),
                        oracle.insert_if_absent(key, step)
                    ),
                    7..=8 => assert_eq!(dut.remove(&key), oracle.remove(&key)),
                    _ => {
                        let parity = (next_u64() % 2) as u32;
                        dut.retain(|_, v| v % 2 == parity);
                        oracle.retain(parity);
                    }
                }
                assert_eq!(
                    key_labels(&dut.keys()),
                    key_labels(&oracle.keys()),
                    "cap={cap} step={step}"
                );
                assert_invariants(&dut);
            }
        }
    }
}
