#![allow(clippy::missing_safety_doc)]

use crate::engine::{EngineConfig, GestureEngine, SystemState};
use crate::gestures::{
    GestureCategory, GestureEvent, GestureId, GestureState, StaticConfig, SwipeConfig,
};
use crate::landmarks::{
    HandFrame, Handedness, NormalizedPoint, TrackingPacket, TrackingState, LANDMARK_COUNT,
};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CHandFrame {
    pub hand_id: u32,
    pub handedness: u32,
    pub handedness_confidence: f32,
    pub confidence: f32,
    pub tracking_state: u32,
    pub landmarks: [f32; LANDMARK_COUNT * 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CGestureEvent {
    pub id: u32,
    pub category: u32,
    pub state: u32,
    pub hand_id: u32,
    pub handedness: u32,
    pub hand_count: u32,
    pub confidence: f32,
    pub timestamp_us: u64,
    pub duration_us: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CStaticConfig {
    pub min_confidence: f32,
    pub pinch_threshold: f32,
    pub confirm_frames: u32,
    pub cooldown_us: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CSwipeConfig {
    pub window_us: u64,
    pub min_samples: usize,
    pub min_distance: f32,
    pub min_duration_us: u64,
    pub max_duration_us: u64,
    pub axis_ratio: f32,
    pub min_confidence: f32,
    pub cooldown_us: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CHandDiagnostic {
    pub finger_mask: u32,
    pub gesture_id: i32,
    pub confidence: f32,
    pub pinch_ratio: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CEngineCounters {
    pub packets_received: u64,
    pub packets_rejected_state: u64,
    pub packets_invalid: u64,
    pub packets_non_monotonic: u64,
    pub tracked_packets: u64,
    pub tracking_lost_packets: u64,
    pub static_evaluations: u64,
    pub swipe_evaluations: u64,
    pub events_emitted: u64,
}

fn handedness_from_u32(value: u32) -> Handedness {
    match value {
        0 => Handedness::Left,
        1 => Handedness::Right,
        _ => Handedness::Unknown,
    }
}

fn tracking_state_from_u32(value: u32) -> TrackingState {
    match value {
        0 => TrackingState::NoHand,
        1 => TrackingState::Tracked,
        2 => TrackingState::TrackingLost,
        _ => TrackingState::Unavailable,
    }
}

fn system_state_from_u32(value: u32) -> Option<SystemState> {
    match value {
        0 => Some(SystemState::Stopped),
        1 => Some(SystemState::CameraReady),
        2 => Some(SystemState::Armed),
        3 => Some(SystemState::Active),
        4 => Some(SystemState::Paused),
        5 => Some(SystemState::TrackingLost),
        6 => Some(SystemState::EmergencyStop),
        7 => Some(SystemState::Error),
        _ => None,
    }
}

fn gesture_id_to_u32(value: GestureId) -> u32 {
    match value {
        GestureId::OpenPalm => 0,
        GestureId::ClosedFist => 1,
        GestureId::Pinch => 2,
        GestureId::IndexPointing => 3,
        GestureId::ThumbsUp => 4,
        GestureId::SwipeLeft => 5,
        GestureId::SwipeRight => 6,
        GestureId::SwipeUp => 7,
        GestureId::SwipeDown => 8,
    }
}

fn gesture_category_to_u32(value: GestureCategory) -> u32 {
    match value {
        GestureCategory::Static => 0,
        GestureCategory::Dynamic => 1,
    }
}

fn gesture_state_to_u32(value: GestureState) -> u32 {
    match value {
        GestureState::Started => 0,
        GestureState::Recognized => 1,
        GestureState::Held => 2,
        GestureState::Released => 3,
        GestureState::Completed => 4,
        GestureState::Invalidated => 5,
    }
}

fn handedness_to_u32(value: Handedness) -> u32 {
    match value {
        Handedness::Left => 0,
        Handedness::Right => 1,
        Handedness::Unknown => 2,
    }
}

fn hand_from_raw(raw: &CHandFrame) -> HandFrame {
    let mut landmarks = [NormalizedPoint::default(); LANDMARK_COUNT];
    for (index, point) in landmarks.iter_mut().enumerate() {
        let base = index * 3;
        *point = NormalizedPoint::new(
            raw.landmarks[base],
            raw.landmarks[base + 1],
            raw.landmarks[base + 2],
        );
    }
    HandFrame {
        hand_id: raw.hand_id,
        handedness: handedness_from_u32(raw.handedness),
        handedness_confidence: raw.handedness_confidence,
        landmarks,
        confidence: raw.confidence,
        tracking_state: tracking_state_from_u32(raw.tracking_state),
    }
}

fn to_c_event(event: GestureEvent) -> CGestureEvent {
    CGestureEvent {
        id: gesture_id_to_u32(event.id),
        category: gesture_category_to_u32(event.category),
        state: gesture_state_to_u32(event.state),
        hand_id: event.hand_id,
        handedness: handedness_to_u32(event.handedness),
        hand_count: event.hand_count as u32,
        confidence: event.confidence,
        timestamp_us: event.timestamp_us,
        duration_us: event.duration_us,
    }
}

fn valid_range(value: f32, low: f32, high: f32) -> bool {
    value.is_finite() && (low..=high).contains(&value)
}

fn valid_raw_hands(hands: &[CHandFrame]) -> bool {
    hands.iter().all(|hand| {
        valid_range(hand.handedness_confidence, 0.0, 1.0)
            && valid_range(hand.confidence, 0.0, 1.0)
            && hand
                .landmarks
                .iter()
                .all(|v| v.is_finite() && (-10.0..=10.0).contains(v))
            && hand
                .landmarks
                .as_chunks::<3>()
                .0
                .iter()
                .all(|point| valid_range(point[0], 0.0, 1.0) && valid_range(point[1], 0.0, 1.0))
    })
}

#[no_mangle]
pub unsafe extern "C" fn aervyn_engine_new() -> *mut GestureEngine {
    let engine = GestureEngine::with_config(EngineConfig::default());
    Box::into_raw(Box::new(engine))
}

#[no_mangle]
pub unsafe extern "C" fn aervyn_engine_new_with_config(
    static_config: CStaticConfig,
    swipe_config: CSwipeConfig,
    tracking_lost_grace_us: u64,
) -> *mut GestureEngine {
    let static_valid = valid_range(static_config.min_confidence, 0.0, 1.0)
        && valid_range(static_config.pinch_threshold, 0.01, 2.0)
        && static_config.confirm_frames >= 1
        && static_config.confirm_frames <= 60;
    let swipe_valid = valid_range(swipe_config.min_distance, 0.01, 2.0)
        && valid_range(swipe_config.axis_ratio, 1.0, 10.0)
        && valid_range(swipe_config.min_confidence, 0.0, 1.0)
        && swipe_config.min_samples >= 2
        && swipe_config.min_samples <= 60
        && swipe_config.window_us > 0
        && swipe_config.min_duration_us <= swipe_config.max_duration_us
        && swipe_config.max_duration_us <= swipe_config.window_us;
    if !static_valid || !swipe_valid || tracking_lost_grace_us > 5_000_000 {
        return std::ptr::null_mut();
    }
    let engine = GestureEngine::with_config(EngineConfig {
        static_config: StaticConfig {
            min_confidence: static_config.min_confidence,
            pinch_threshold: static_config.pinch_threshold,
            confirm_frames: static_config.confirm_frames,
            cooldown_us: static_config.cooldown_us,
        },
        swipe_config: SwipeConfig {
            window_us: swipe_config.window_us,
            min_samples: swipe_config.min_samples,
            min_distance: swipe_config.min_distance,
            min_duration_us: swipe_config.min_duration_us,
            max_duration_us: swipe_config.max_duration_us,
            axis_ratio: swipe_config.axis_ratio,
            min_confidence: swipe_config.min_confidence,
            cooldown_us: swipe_config.cooldown_us,
        },
        tracking_lost_grace_us,
    });
    Box::into_raw(Box::new(engine))
}

#[no_mangle]
pub unsafe extern "C" fn aervyn_engine_set_static_config(
    engine: *mut GestureEngine,
    config: CStaticConfig,
) -> bool {
    if engine.is_null()
        || !valid_range(config.min_confidence, 0.0, 1.0)
        || !valid_range(config.pinch_threshold, 0.01, 2.0)
        || config.confirm_frames < 1
        || config.confirm_frames > 60
    {
        return false;
    }
    (*engine).set_static_config(StaticConfig {
        min_confidence: config.min_confidence,
        pinch_threshold: config.pinch_threshold,
        confirm_frames: config.confirm_frames,
        cooldown_us: config.cooldown_us,
    });
    true
}

#[no_mangle]
pub unsafe extern "C" fn aervyn_engine_set_swipe_config(
    engine: *mut GestureEngine,
    config: CSwipeConfig,
) -> bool {
    if engine.is_null()
        || !valid_range(config.min_distance, 0.01, 2.0)
        || !valid_range(config.axis_ratio, 1.0, 10.0)
        || !valid_range(config.min_confidence, 0.0, 1.0)
        || config.min_samples < 2
        || config.min_samples > 60
        || config.window_us == 0
        || config.min_duration_us > config.max_duration_us
        || config.max_duration_us > config.window_us
    {
        return false;
    }
    (*engine).set_swipe_config(SwipeConfig {
        window_us: config.window_us,
        min_samples: config.min_samples,
        min_distance: config.min_distance,
        min_duration_us: config.min_duration_us,
        max_duration_us: config.max_duration_us,
        axis_ratio: config.axis_ratio,
        min_confidence: config.min_confidence,
        cooldown_us: config.cooldown_us,
    });
    true
}

#[no_mangle]
pub unsafe extern "C" fn aervyn_engine_counters(engine: *mut GestureEngine) -> CEngineCounters {
    if engine.is_null() {
        return CEngineCounters::default();
    }
    let c = (*engine).counters();
    CEngineCounters {
        packets_received: c.packets_received,
        packets_rejected_state: c.packets_rejected_state,
        packets_invalid: c.packets_invalid,
        packets_non_monotonic: c.packets_non_monotonic,
        tracked_packets: c.tracked_packets,
        tracking_lost_packets: c.tracking_lost_packets,
        static_evaluations: c.static_evaluations,
        swipe_evaluations: c.swipe_evaluations,
        events_emitted: c.events_emitted,
    }
}

#[no_mangle]
pub unsafe extern "C" fn aervyn_engine_free(engine: *mut GestureEngine) {
    if !engine.is_null() {
        drop(Box::from_raw(engine));
    }
}

#[no_mangle]
pub unsafe extern "C" fn aervyn_engine_transition(engine: *mut GestureEngine, next: u32) -> bool {
    if engine.is_null() {
        return false;
    }
    match system_state_from_u32(next) {
        Some(state) => (*engine).transition(state),
        None => false,
    }
}

#[no_mangle]
pub unsafe extern "C" fn aervyn_engine_emergency_stop(engine: *mut GestureEngine) -> u32 {
    if engine.is_null() {
        return 1;
    }
    match (*engine).emergency_stop() {
        crate::engine::InputReleasePolicy::ReleaseHeldInputs => 0,
        crate::engine::InputReleasePolicy::NoHeldInputs => 1,
    }
}

#[no_mangle]
pub unsafe extern "C" fn aervyn_engine_process(
    engine: *mut GestureEngine,
    timestamp_us: u64,
    frame_width: u32,
    frame_height: u32,
    hands_ptr: *const CHandFrame,
    hands_len: usize,
    state: u32,
    out_events: *mut CGestureEvent,
    out_capacity: usize,
) -> usize {
    if engine.is_null()
        || frame_width == 0
        || frame_height == 0
        || hands_len > 2
        || out_capacity > 64
        || (hands_len > 0 && hands_ptr.is_null())
    {
        return 0;
    }
    let raw_hands = if hands_len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(hands_ptr, hands_len)
    };
    if !valid_raw_hands(raw_hands) {
        return 0;
    }
    let hands: Vec<HandFrame> = raw_hands.iter().map(hand_from_raw).collect();
    let packet = TrackingPacket {
        timestamp_us,
        frame_width,
        frame_height,
        hands,
        state: tracking_state_from_u32(state),
    };
    let events = (*engine).process(&packet);
    if out_events.is_null() || out_capacity == 0 {
        return events.len();
    }
    let output = std::slice::from_raw_parts_mut(out_events, out_capacity);
    let count = events.len().min(out_capacity);
    for (slot, event) in events.into_iter().take(count).enumerate() {
        output[slot] = to_c_event(event);
    }
    count
}

#[no_mangle]
pub unsafe extern "C" fn aervyn_hand_diagnostic(hand: *const CHandFrame) -> CHandDiagnostic {
    if hand.is_null() || !valid_raw_hands(std::slice::from_raw_parts(hand, 1)) {
        return CHandDiagnostic {
            finger_mask: 0,
            gesture_id: -1,
            confidence: 0.0,
            pinch_ratio: f32::NAN,
        };
    }
    let frame = hand_from_raw(&*hand);
    let mask = frame
        .extended_fingers()
        .iter()
        .enumerate()
        .fold(0u32, |acc, (index, extended)| {
            acc | ((*extended as u32) << index)
        });
    let (gesture_id, confidence) =
        match crate::gestures::classify_static(&frame, &StaticConfig::default()) {
            Some((id, confidence)) => (gesture_id_to_u32(id) as i32, confidence),
            None => (-1, 0.0),
        };
    CHandDiagnostic {
        finger_mask: mask,
        gesture_id,
        confidence,
        pinch_ratio: frame.pinch_ratio(),
    }
}
