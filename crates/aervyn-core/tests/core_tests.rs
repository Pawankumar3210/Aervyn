use aervyn_core::*;

fn base_landmarks() -> [NormalizedPoint; LANDMARK_COUNT] {
    let coords: [(f32, f32); LANDMARK_COUNT] = [
        (0.50, 0.80),
        (0.42, 0.75),
        (0.36, 0.70),
        (0.32, 0.65),
        (0.28, 0.60),
        (0.45, 0.62),
        (0.45, 0.52),
        (0.45, 0.44),
        (0.45, 0.36),
        (0.50, 0.60),
        (0.50, 0.48),
        (0.50, 0.40),
        (0.50, 0.32),
        (0.55, 0.62),
        (0.55, 0.52),
        (0.55, 0.44),
        (0.55, 0.36),
        (0.60, 0.65),
        (0.60, 0.57),
        (0.60, 0.50),
        (0.60, 0.43),
    ];
    let mut pts = [NormalizedPoint::default(); LANDMARK_COUNT];
    for (i, (x, y)) in coords.iter().enumerate() {
        pts[i] = NormalizedPoint::new(*x, *y, 0.0);
    }
    pts
}

fn fold_finger(pts: &mut [NormalizedPoint; LANDMARK_COUNT], mcp: usize, tip: usize) {
    pts[tip] = pts[mcp];
}

fn fold_thumb(pts: &mut [NormalizedPoint; LANDMARK_COUNT]) {
    pts[4] = NormalizedPoint::new(0.45, 0.62, 0.0);
    pts[3] = NormalizedPoint::new(0.38, 0.66, 0.0);
}

fn hand_with(fingers: [bool; 5], hand_id: u32, handedness: Handedness) -> HandFrame {
    let mut pts = base_landmarks();
    if !fingers[0] {
        fold_thumb(&mut pts);
    }
    if !fingers[1] {
        fold_finger(&mut pts, 5, 8);
    }
    if !fingers[2] {
        fold_finger(&mut pts, 9, 12);
    }
    if !fingers[3] {
        fold_finger(&mut pts, 13, 16);
    }
    if !fingers[4] {
        fold_finger(&mut pts, 17, 20);
    }
    HandFrame {
        hand_id,
        handedness,
        handedness_confidence: 0.95,
        landmarks: pts,
        confidence: 0.9,
        tracking_state: TrackingState::Tracked,
    }
}

fn packet(ts: u64, hands: Vec<HandFrame>) -> TrackingPacket {
    let state = if hands.is_empty() {
        TrackingState::NoHand
    } else {
        TrackingState::Tracked
    };
    TrackingPacket {
        timestamp_us: ts,
        frame_width: 640,
        frame_height: 480,
        hands,
        state,
    }
}

fn active_engine() -> GestureEngine {
    let mut engine = GestureEngine::new(StaticConfig::default(), SwipeConfig::default());
    assert!(engine.transition(SystemState::CameraReady));
    assert!(engine.transition(SystemState::Armed));
    assert!(engine.transition(SystemState::Active));
    engine
}

#[test]
fn normalized_point_distance_and_fields() {
    let a = NormalizedPoint::new(0.0, 0.0, 0.0);
    let b = NormalizedPoint::new(3.0, 4.0, 0.0);
    assert!((a.distance_2d(b) - 5.0).abs() < 1e-6);
    assert_eq!(LANDMARK_COUNT, 21);
}

#[test]
fn finger_state_logic() {
    let open = hand_with([true, true, true, true, true], 1, Handedness::Right);
    assert_eq!(open.extended_fingers(), [true, true, true, true, true]);
    let fist = hand_with([false, false, false, false, false], 1, Handedness::Right);
    assert_eq!(fist.extended_fingers(), [false, false, false, false, false]);
    let point = hand_with([false, true, false, false, false], 1, Handedness::Left);
    assert_eq!(point.extended_fingers(), [false, true, false, false, false]);
}

#[test]
fn pinch_threshold_classification() {
    let config = StaticConfig::default();
    let mut open = hand_with([true, true, true, true, true], 1, Handedness::Right);
    open.landmarks[4] = open.landmarks[8];
    let (id, confidence) = classify_static(&open, &config).unwrap();
    assert_eq!(id, GestureId::Pinch);
    assert!(confidence > 0.9);
    assert!(open.pinch_ratio() < config.pinch_threshold);
}

#[test]
fn index_pointing_with_relaxed_middle_and_pinky() {
    let config = StaticConfig::default();
    let hand = hand_with([false, true, true, false, true], 1, Handedness::Right);
    assert_eq!(
        classify_static(&hand, &config).unwrap().0,
        GestureId::IndexPointing
    );
}

#[test]
fn pinch_with_folded_index() {
    let config = StaticConfig::default();
    let mut hand = hand_with([false, false, false, false, false], 1, Handedness::Right);
    hand.landmarks[4] = NormalizedPoint::new(0.36, 0.55, 0.0);
    hand.landmarks[8] = NormalizedPoint::new(0.37, 0.56, 0.0);
    let (id, confidence) = classify_static(&hand, &config).unwrap();
    assert_eq!(id, GestureId::Pinch);
    assert!(confidence > 0.7);
}

#[test]
fn static_gesture_classification() {
    let config = StaticConfig::default();
    assert_eq!(
        classify_static(
            &hand_with([true, true, true, true, true], 1, Handedness::Right),
            &config
        )
        .unwrap()
        .0,
        GestureId::OpenPalm
    );
    assert_eq!(
        classify_static(
            &hand_with([false, false, false, false, false], 1, Handedness::Right),
            &config
        )
        .unwrap()
        .0,
        GestureId::ClosedFist
    );
    assert_eq!(
        classify_static(
            &hand_with([false, true, false, false, false], 1, Handedness::Left),
            &config
        )
        .unwrap()
        .0,
        GestureId::IndexPointing
    );
    assert_eq!(
        classify_static(
            &hand_with([true, false, false, false, false], 1, Handedness::Right),
            &config
        )
        .unwrap()
        .0,
        GestureId::ThumbsUp
    );
}

#[test]
fn swipe_directions() {
    let config = SwipeConfig::default();
    let cases = [
        (-0.2, 0.0, GestureId::SwipeLeft),
        (0.2, 0.0, GestureId::SwipeRight),
        (0.0, -0.2, GestureId::SwipeUp),
        (0.0, 0.2, GestureId::SwipeDown),
    ];
    for (dx, dy, expected) in cases {
        let mut detector = SwipeDetector::new(config);
        let mut start = hand_with([true, true, true, true, true], 1, Handedness::Right);
        let center = start.palm_center();
        let events = detector.update(&[start.clone()], 1, 0);
        assert!(events.is_empty());
        let shift = NormalizedPoint::new(dx, dy, 0.0);
        for h in start.landmarks.iter_mut() {
            *h = NormalizedPoint::new(h.x + shift.x, h.y + shift.y, h.z);
        }
        assert!((start.palm_center().x - (center.x + dx)).abs() < 1e-6);
        let events = detector.update(&[start], 1, 100_000);
        assert_eq!(events.len(), 1, "expected swipe for {:?}", expected);
        assert_eq!(events[0].id, expected);
        assert_eq!(events[0].category, GestureCategory::Dynamic);
    }
}

#[test]
fn swipe_filtering_rejects_small_and_diagonal_motion() {
    let config = SwipeConfig::default();
    let mut detector = SwipeDetector::new(config);
    let start = hand_with([true, true, true, true, true], 1, Handedness::Right);
    detector.update(std::slice::from_ref(&start), 1, 0);
    let mut small = start.clone();
    small.landmarks.iter_mut().for_each(|p| p.x += 0.02);
    assert!(detector.update(&[small], 1, 100_000).is_empty());

    let mut detector2 = SwipeDetector::new(config);
    detector2.update(std::slice::from_ref(&start), 1, 0);
    let mut diag = start.clone();
    diag.landmarks.iter_mut().for_each(|p| {
        p.x += 0.15;
        p.y += 0.15;
    });
    assert!(detector2.update(&[diag], 1, 100_000).is_empty());
}

#[test]
fn static_lifecycle_and_cooldown() {
    let mut engine = active_engine();
    let fist = hand_with([false, false, false, false, false], 1, Handedness::Right);
    let mut recognized = 0;
    let mut held = 0;
    let mut released = 0;
    for step in 0..8 {
        let events = engine.process(&packet(step * 20_000, vec![fist.clone()]));
        for e in events {
            match e.state {
                GestureState::Recognized => recognized += 1,
                GestureState::Held => held += 1,
                GestureState::Released => released += 1,
                _ => {}
            }
        }
    }
    assert_eq!(recognized, 1);
    assert!(held >= 1);
    assert_eq!(released, 0);

    let open = hand_with([true, true, true, true, true], 1, Handedness::Right);
    let events = engine.process(&packet(200_000, vec![open]));
    assert!(events
        .iter()
        .any(|e| e.state == GestureState::Released && e.id == GestureId::ClosedFist));
}

#[test]
fn two_hand_event_representation() {
    let mut engine = active_engine();
    let left = hand_with([true, true, true, true, true], 1, Handedness::Left);
    let right = hand_with([false, false, false, false, false], 2, Handedness::Right);
    let mut saw_two = false;
    for step in 0..4 {
        let events = engine.process(&packet(step * 20_000, vec![left.clone(), right.clone()]));
        for e in events {
            assert_eq!(e.hand_count, 2);
            if e.hand_id == 2 && e.id == GestureId::ClosedFist {
                saw_two = true;
            }
        }
    }
    assert!(saw_two);
}

#[test]
fn emergency_stop_and_release_behavior() {
    let mut engine = active_engine();
    let fist = hand_with([false, false, false, false, false], 1, Handedness::Right);
    for step in 0..4 {
        engine.process(&packet(step * 20_000, vec![fist.clone()]));
    }
    assert_eq!(
        engine.emergency_stop(),
        InputReleasePolicy::ReleaseHeldInputs
    );
    assert_eq!(engine.state(), SystemState::EmergencyStop);
    let before = engine.release_events();
    assert!(engine.process(&packet(200_000, vec![fist])).is_empty());
    assert_eq!(engine.release_events(), before);
}

#[test]
fn tracking_loss_releases_state() {
    let mut engine = active_engine();
    let fist = hand_with([false, false, false, false, false], 1, Handedness::Right);
    for step in 0..4 {
        engine.process(&packet(step * 20_000, vec![fist.clone()]));
    }
    let events = engine.process(&packet(100_000, vec![]));
    assert!(events.is_empty());
    assert_eq!(engine.state(), SystemState::TrackingLost);
    assert!(engine.release_events() >= 1);
    assert!(engine.transition(SystemState::Active));
}

#[test]
fn invalid_frame_handling() {
    let mut engine = active_engine();
    let fist = hand_with([false, false, false, false, false], 1, Handedness::Right);
    let mut bad = packet(0, vec![fist.clone()]);
    bad.frame_width = 0;
    assert!(engine.process(&bad).is_empty());
    assert_eq!(engine.state(), SystemState::Error);

    let mut engine2 = active_engine();
    let mut nan = packet(0, vec![fist.clone()]);
    nan.hands[0].confidence = f32::NAN;
    assert!(engine2.process(&nan).is_empty());
    assert_eq!(engine2.state(), SystemState::Error);

    let mut engine3 = active_engine();
    engine3.process(&packet(100_000, vec![fist.clone()]));
    assert!(engine3.process(&packet(50_000, vec![fist])).is_empty());
    assert_eq!(engine3.state(), SystemState::Error);
}

#[test]
fn camera_shutdown_and_state_transitions() {
    let mut engine = active_engine();
    assert!(!engine.transition(SystemState::Active));
    assert!(engine.transition(SystemState::Paused));
    assert!(engine.transition(SystemState::Active));
    assert!(engine.transition(SystemState::Stopped));
    let fist = hand_with([false, false, false, false, false], 1, Handedness::Right);
    assert!(engine.process(&packet(0, vec![fist])).is_empty());
}

#[test]
fn gesture_lifecycle_emits_all_states() {
    let mut engine = active_engine();
    let fist = hand_with([false, false, false, false, false], 1, Handedness::Right);
    let mut states = Vec::new();
    for step in 0..4 {
        for event in engine.process(&packet(step * 20_000, vec![fist.clone()])) {
            states.push(event.state);
        }
    }
    let open = hand_with([true, true, true, true, true], 1, Handedness::Right);
    for event in engine.process(&packet(100_000, vec![open])) {
        states.push(event.state);
    }
    assert!(states.contains(&GestureState::Started));
    assert!(states.contains(&GestureState::Recognized));
    assert!(states.contains(&GestureState::Held));
    assert!(states.contains(&GestureState::Released));
    assert!(states.contains(&GestureState::Completed));
}

#[test]
fn tracking_lost_grace_preserves_recognition() {
    let mut engine = GestureEngine::with_config(EngineConfig {
        tracking_lost_grace_us: 250_000,
        ..EngineConfig::default()
    });
    assert!(engine.transition(SystemState::CameraReady));
    assert!(engine.transition(SystemState::Armed));
    assert!(engine.transition(SystemState::Active));
    let fist = hand_with([false, false, false, false, false], 1, Handedness::Right);
    for step in 0..2 {
        engine.process(&packet(step * 20_000, vec![fist.clone()]));
    }
    assert!(engine.process(&packet(60_000, vec![])).is_empty());
    assert_eq!(engine.state(), SystemState::Active);
    let events = engine.process(&packet(80_000, vec![fist.clone()]));
    assert!(events
        .iter()
        .any(|e| e.state == GestureState::Recognized && e.id == GestureId::ClosedFist));
    let events = engine.process(&packet(400_000, vec![]));
    assert!(events.is_empty());
    assert_eq!(engine.state(), SystemState::TrackingLost);
}

#[test]
fn tracking_loss_recovers_on_tracked_packet() {
    let mut engine = active_engine();
    assert!(engine.process(&packet(0, vec![])).is_empty());
    assert_eq!(engine.state(), SystemState::TrackingLost);
    let fist = hand_with([false, false, false, false, false], 1, Handedness::Right);
    let mut recognized = false;
    for step in 1..6 {
        for event in engine.process(&packet(step * 20_000, vec![fist.clone()])) {
            if event.state == GestureState::Recognized {
                recognized = true;
            }
        }
    }
    assert!(recognized);
    assert_eq!(engine.state(), SystemState::Active);
}

#[test]
fn swipe_min_samples_suppresses_two_sample_trigger() {
    let config = SwipeConfig {
        min_samples: 3,
        ..SwipeConfig::default()
    };
    let start = hand_with([true, true, true, true, true], 1, Handedness::Right);
    let mut detector = SwipeDetector::new(config);
    detector.update(std::slice::from_ref(&start), 1, 0);
    let mut shifted = start.clone();
    shifted.landmarks.iter_mut().for_each(|p| p.x += 0.2);
    assert!(detector.update(&[shifted], 1, 100_000).is_empty());
}

#[test]
fn ffi_validation_and_counters() {
    use aervyn_core::ffi::*;
    unsafe {
        let engine = aervyn_engine_new_with_config(
            CStaticConfig {
                min_confidence: 0.6,
                pinch_threshold: 0.35,
                confirm_frames: 3,
                cooldown_us: 250_000,
            },
            CSwipeConfig {
                window_us: 350_000,
                min_samples: 2,
                min_distance: 0.12,
                min_duration_us: 50_000,
                max_duration_us: 350_000,
                axis_ratio: 1.6,
                min_confidence: 0.6,
                cooldown_us: 350_000,
            },
            250_000,
        );
        assert!(!engine.is_null());
        assert!(aervyn_engine_transition(engine, 1));
        assert!(aervyn_engine_transition(engine, 2));
        assert!(aervyn_engine_transition(engine, 3));

        let mut hand = CHandFrame {
            hand_id: 1,
            handedness: 1,
            handedness_confidence: 0.95,
            confidence: 0.95,
            tracking_state: 1,
            landmarks: [0.0; LANDMARK_COUNT * 3],
        };
        let base = base_landmarks();
        for (index, point) in base.iter().enumerate() {
            hand.landmarks[index * 3] = point.x;
            hand.landmarks[index * 3 + 1] = point.y;
            hand.landmarks[index * 3 + 2] = point.z;
        }
        let mut out = [CGestureEvent {
            id: 0,
            category: 0,
            state: 0,
            hand_id: 0,
            handedness: 0,
            hand_count: 0,
            confidence: 0.0,
            timestamp_us: 0,
            duration_us: 0,
        }; 16];
        assert_eq!(
            aervyn_engine_process(engine, 0, 0, 480, &hand, 1, 1, out.as_mut_ptr(), 16),
            0
        );
        assert_eq!(aervyn_engine_counters(engine).packets_received, 0);

        let mut nan_hand = hand;
        nan_hand.landmarks[0] = f32::NAN;
        assert_eq!(
            aervyn_engine_process(
                engine,
                20_000,
                640,
                480,
                &nan_hand,
                1,
                1,
                out.as_mut_ptr(),
                16
            ),
            0
        );
        assert_eq!(aervyn_engine_counters(engine).packets_received, 0);

        for step in 1..5 {
            aervyn_engine_process(
                engine,
                step * 20_000,
                640,
                480,
                &hand,
                1,
                1,
                out.as_mut_ptr(),
                16,
            );
        }
        let counters = aervyn_engine_counters(engine);
        assert!(counters.tracked_packets >= 4);
        assert!(counters.events_emitted >= 1);

        aervyn_engine_free(engine);
        aervyn_engine_free(std::ptr::null_mut());
    }
}
