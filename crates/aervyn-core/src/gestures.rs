use crate::landmarks::{HandFrame, Handedness, INDEX_MCP, INDEX_TIP, THUMB_IP, THUMB_TIP, WRIST};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GestureId {
    OpenPalm,
    ClosedFist,
    Pinch,
    IndexPointing,
    ThumbsUp,
    SwipeLeft,
    SwipeRight,
    SwipeUp,
    SwipeDown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GestureCategory {
    Static,
    Dynamic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GestureState {
    Started,
    Recognized,
    Held,
    Released,
    Completed,
    Invalidated,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GestureEvent {
    pub id: GestureId,
    pub category: GestureCategory,
    pub state: GestureState,
    pub hand_id: u32,
    pub handedness: Handedness,
    pub hand_count: usize,
    pub confidence: f32,
    pub timestamp_us: u64,
    pub duration_us: u64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StaticConfig {
    pub min_confidence: f32,
    pub pinch_threshold: f32,
    pub confirm_frames: u32,
    pub cooldown_us: u64,
}

impl Default for StaticConfig {
    fn default() -> Self {
        Self {
            min_confidence: 0.6,
            pinch_threshold: 0.35,
            confirm_frames: 3,
            cooldown_us: 250_000,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SwipeConfig {
    pub window_us: u64,
    pub min_samples: usize,
    pub min_distance: f32,
    pub min_duration_us: u64,
    pub max_duration_us: u64,
    pub axis_ratio: f32,
    pub min_confidence: f32,
    pub cooldown_us: u64,
}

impl Default for SwipeConfig {
    fn default() -> Self {
        Self {
            window_us: 350_000,
            min_samples: 2,
            min_distance: 0.12,
            min_duration_us: 50_000,
            max_duration_us: 350_000,
            axis_ratio: 1.6,
            min_confidence: 0.6,
            cooldown_us: 350_000,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct SwipeSample {
    timestamp_us: u64,
    x: f32,
    y: f32,
}

#[derive(Debug, Clone)]
pub struct StaticClassifier {
    config: StaticConfig,
    candidates: [Option<(GestureId, u32, u64)>; 2],
    active: [Option<(GestureId, u64)>; 2],
    last_fired: [Option<(GestureId, u64)>; 2],
}

impl StaticClassifier {
    pub fn new(config: StaticConfig) -> Self {
        Self {
            config,
            candidates: [None; 2],
            active: [None; 2],
            last_fired: [None; 2],
        }
    }

    pub fn update(
        &mut self,
        hands: &[HandFrame],
        hand_count: usize,
        timestamp_us: u64,
    ) -> Vec<GestureEvent> {
        let mut events = Vec::new();
        if hands.len() > 2 {
            return events;
        }

        for slot in 0..hands.len() {
            let hand = &hands[slot];
            if hand.tracking_state != crate::landmarks::TrackingState::Tracked
                || hand.confidence < self.config.min_confidence
            {
                self.candidates[slot] = None;
                if let Some((id, started)) = self.active[slot].take() {
                    events.push(self.make_event(
                        id,
                        GestureState::Released,
                        hand,
                        hand_count,
                        timestamp_us,
                        started,
                    ));
                    events.push(self.make_event(
                        id,
                        GestureState::Invalidated,
                        hand,
                        hand_count,
                        timestamp_us,
                        started,
                    ));
                }
                continue;
            }

            let detected = classify_static(hand, &self.config);
            match detected {
                Some((id, confidence)) if confidence >= self.config.min_confidence => {
                    let continuing =
                        matches!(self.active[slot], Some((active_id, _)) if active_id == id);
                    if let Some((active_id, started)) = self.active[slot] {
                        if active_id != id {
                            self.active[slot] = None;
                            events.push(self.make_event(
                                active_id,
                                GestureState::Released,
                                hand,
                                hand_count,
                                timestamp_us,
                                started,
                            ));
                            events.push(self.make_event(
                                active_id,
                                GestureState::Completed,
                                hand,
                                hand_count,
                                timestamp_us,
                                started,
                            ));
                        }
                    }
                    let in_cooldown = !continuing
                        && matches!(self.last_fired[slot], Some((last_id, last_ts)) if last_id == id && timestamp_us.saturating_sub(last_ts) < self.config.cooldown_us);
                    if in_cooldown {
                        self.candidates[slot] = None;
                        continue;
                    }
                    match self.candidates[slot] {
                        Some((cand_id, count, first_ts)) if cand_id == id => {
                            let next_count = count + 1;
                            if let Some((active_id, active_started)) = self.active[slot] {
                                if active_id == id {
                                    self.candidates[slot] = Some((id, next_count, first_ts));
                                    events.push(self.make_event(
                                        id,
                                        GestureState::Held,
                                        hand,
                                        hand_count,
                                        timestamp_us,
                                        active_started,
                                    ));
                                    continue;
                                }
                            }
                            if next_count >= self.config.confirm_frames {
                                self.candidates[slot] = None;
                                self.active[slot] = Some((id, first_ts));
                                events.push(self.make_event(
                                    id,
                                    GestureState::Recognized,
                                    hand,
                                    hand_count,
                                    timestamp_us,
                                    first_ts,
                                ));
                                self.last_fired[slot] = Some((id, timestamp_us));
                            } else {
                                self.candidates[slot] = Some((id, next_count, first_ts));
                            }
                        }
                        _ => {
                            self.candidates[slot] = Some((id, 1, timestamp_us));
                            if let Some((active_id, active_started)) = self.active[slot] {
                                if active_id == id {
                                    events.push(self.make_event(
                                        id,
                                        GestureState::Held,
                                        hand,
                                        hand_count,
                                        timestamp_us,
                                        active_started,
                                    ));
                                    continue;
                                }
                            }
                            events.push(self.make_event(
                                id,
                                GestureState::Started,
                                hand,
                                hand_count,
                                timestamp_us,
                                timestamp_us,
                            ));
                        }
                    }
                }
                _ => {
                    self.candidates[slot] = None;
                    if let Some((id, started)) = self.active[slot].take() {
                        events.push(self.make_event(
                            id,
                            GestureState::Released,
                            hand,
                            hand_count,
                            timestamp_us,
                            started,
                        ));
                        events.push(self.make_event(
                            id,
                            GestureState::Completed,
                            hand,
                            hand_count,
                            timestamp_us,
                            started,
                        ));
                    }
                }
            }
        }
        events
    }

    pub fn reset(&mut self) {
        self.candidates = [None; 2];
        self.active = [None; 2];
        self.last_fired = [None; 2];
    }

    fn make_event(
        &self,
        id: GestureId,
        state: GestureState,
        hand: &HandFrame,
        hand_count: usize,
        timestamp_us: u64,
        started_us: u64,
    ) -> GestureEvent {
        GestureEvent {
            id,
            category: GestureCategory::Static,
            state,
            hand_id: hand.hand_id,
            handedness: hand.handedness,
            hand_count,
            confidence: hand.confidence,
            timestamp_us,
            duration_us: timestamp_us.saturating_sub(started_us),
        }
    }
}

pub fn classify_static(hand: &HandFrame, config: &StaticConfig) -> Option<(GestureId, f32)> {
    let fingers = hand.extended_fingers();
    let extended_count = fingers.iter().filter(|&&e| e).count();

    let pinch_ratio = hand.pinch_ratio();
    let tip_to_index_mcp = hand.landmarks[THUMB_TIP].distance_2d(hand.landmarks[INDEX_MCP]);
    let index_tip_to_mcp = hand.landmarks[INDEX_TIP].distance_2d(hand.landmarks[INDEX_MCP]);
    if pinch_ratio < config.pinch_threshold
        && hand.landmarks[THUMB_TIP].distance_2d(hand.landmarks[INDEX_TIP])
            < tip_to_index_mcp * 0.85
        && index_tip_to_mcp > hand.palm_size() * 0.15
    {
        let confidence = (1.0 - pinch_ratio / config.pinch_threshold).clamp(0.0, 1.0);
        return Some((GestureId::Pinch, confidence));
    }

    let thumb_up = hand.landmarks[THUMB_TIP].y < hand.landmarks[THUMB_IP].y
        && hand.landmarks[THUMB_TIP].y < hand.landmarks[INDEX_MCP].y
        && hand.landmarks[THUMB_TIP].y < hand.landmarks[WRIST].y
        && (fingers[0] || pinch_ratio < config.pinch_threshold * 1.5);
    if thumb_up && !fingers[1] && !fingers[2] && !fingers[3] && !fingers[4] {
        return Some((GestureId::ThumbsUp, 0.9));
    }

    if fingers[1] && !fingers[3] && !fingers[0] {
        return Some((GestureId::IndexPointing, 0.9));
    }

    if extended_count >= 5 {
        return Some((GestureId::OpenPalm, 0.9));
    }

    if extended_count <= 1 && !fingers[0] {
        return Some((GestureId::ClosedFist, 0.9));
    }

    None
}

#[derive(Debug, Clone)]
pub struct SwipeDetector {
    config: SwipeConfig,
    samples: [Vec<SwipeSample>; 2],
    last_fired: [Option<(GestureId, u64)>; 2],
}

impl SwipeDetector {
    pub fn new(config: SwipeConfig) -> Self {
        Self {
            config,
            samples: [Vec::new(), Vec::new()],
            last_fired: [None; 2],
        }
    }

    pub fn update(
        &mut self,
        hands: &[HandFrame],
        hand_count: usize,
        timestamp_us: u64,
    ) -> Vec<GestureEvent> {
        let mut events = Vec::new();
        if hands.len() > 2 {
            return events;
        }

        for slot in 0..hands.len() {
            let hand = &hands[slot];
            let window = &mut self.samples[slot];
            if hand.tracking_state != crate::landmarks::TrackingState::Tracked
                || hand.confidence < self.config.min_confidence
            {
                window.clear();
                continue;
            }

            let center = hand.palm_center();
            window.push(SwipeSample {
                timestamp_us,
                x: center.x,
                y: center.y,
            });
            window.retain(|s| timestamp_us.saturating_sub(s.timestamp_us) <= self.config.window_us);

            if window.len() < self.config.min_samples.max(2) {
                continue;
            }
            let oldest = window[0];
            let elapsed = timestamp_us.saturating_sub(oldest.timestamp_us);
            if elapsed < self.config.min_duration_us || elapsed > self.config.max_duration_us {
                continue;
            }

            let dx = center.x - oldest.x;
            let dy = center.y - oldest.y;
            let adx = dx.abs();
            let ady = dy.abs();
            let max = adx.max(ady);
            let min = adx.min(ady);
            if max < self.config.min_distance
                || min > f32::EPSILON && max / min < self.config.axis_ratio
            {
                continue;
            }

            let id = if adx >= ady {
                if dx > 0.0 {
                    GestureId::SwipeRight
                } else {
                    GestureId::SwipeLeft
                }
            } else if dy > 0.0 {
                GestureId::SwipeDown
            } else {
                GestureId::SwipeUp
            };

            let in_cooldown = matches!(self.last_fired[slot], Some((last_id, last_ts)) if last_id == id && timestamp_us.saturating_sub(last_ts) < self.config.cooldown_us);
            if in_cooldown {
                continue;
            }

            let confidence = (max / self.config.min_distance).min(1.0) * hand.confidence;
            if confidence < self.config.min_confidence {
                continue;
            }

            window.clear();
            self.last_fired[slot] = Some((id, timestamp_us));
            events.push(GestureEvent {
                id,
                category: GestureCategory::Dynamic,
                state: GestureState::Completed,
                hand_id: hand.hand_id,
                handedness: hand.handedness,
                hand_count,
                confidence,
                timestamp_us,
                duration_us: elapsed,
            });
        }
        events
    }

    pub fn reset(&mut self) {
        self.samples = [Vec::new(), Vec::new()];
        self.last_fired = [None; 2];
    }
}
