use crate::gestures::{GestureEvent, StaticClassifier, StaticConfig, SwipeConfig, SwipeDetector};
use crate::landmarks::{TrackingPacket, TrackingState};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SystemState {
    Stopped,
    CameraReady,
    Armed,
    Active,
    Paused,
    TrackingLost,
    EmergencyStop,
    Error,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputReleasePolicy {
    ReleaseHeldInputs,
    NoHeldInputs,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct EngineConfig {
    pub static_config: StaticConfig,
    pub swipe_config: SwipeConfig,
    pub tracking_lost_grace_us: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EngineCounters {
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

pub struct GestureEngine {
    state: SystemState,
    config: EngineConfig,
    static_classifier: StaticClassifier,
    swipe_detector: SwipeDetector,
    last_packet_us: Option<u64>,
    last_tracked_us: Option<u64>,
    release_events: u64,
    counters: EngineCounters,
}

impl GestureEngine {
    pub fn new(static_config: StaticConfig, swipe_config: SwipeConfig) -> Self {
        Self::with_config(EngineConfig {
            static_config,
            swipe_config,
            tracking_lost_grace_us: 0,
        })
    }

    pub fn with_config(config: EngineConfig) -> Self {
        Self {
            state: SystemState::Stopped,
            static_classifier: StaticClassifier::new(config.static_config),
            swipe_detector: SwipeDetector::new(config.swipe_config),
            config,
            last_packet_us: None,
            last_tracked_us: None,
            release_events: 0,
            counters: EngineCounters::default(),
        }
    }

    pub fn set_static_config(&mut self, config: StaticConfig) {
        self.config.static_config = config;
        self.static_classifier = StaticClassifier::new(config);
    }

    pub fn set_swipe_config(&mut self, config: SwipeConfig) {
        self.config.swipe_config = config;
        self.swipe_detector = SwipeDetector::new(config);
    }

    pub fn set_tracking_lost_grace(&mut self, grace_us: u64) {
        self.config.tracking_lost_grace_us = grace_us;
    }

    pub fn counters(&self) -> EngineCounters {
        self.counters
    }

    pub fn state(&self) -> SystemState {
        self.state
    }

    pub fn release_events(&self) -> u64 {
        self.release_events
    }

    pub fn transition(&mut self, next: SystemState) -> bool {
        let valid = matches!(
            (self.state, next),
            (_, SystemState::EmergencyStop)
                | (SystemState::EmergencyStop, SystemState::Stopped)
                | (SystemState::Stopped, SystemState::CameraReady)
                | (SystemState::CameraReady, SystemState::Armed)
                | (SystemState::Armed, SystemState::Active)
                | (SystemState::Active, SystemState::Paused)
                | (SystemState::Paused, SystemState::Active)
                | (SystemState::Active, SystemState::TrackingLost)
                | (SystemState::TrackingLost, SystemState::Active)
                | (
                    SystemState::Armed | SystemState::Active | SystemState::Paused,
                    SystemState::Stopped
                )
                | (_, SystemState::Error)
        );
        if valid {
            self.state = next;
            if matches!(
                next,
                SystemState::EmergencyStop
                    | SystemState::Paused
                    | SystemState::Stopped
                    | SystemState::TrackingLost
                    | SystemState::Error
            ) {
                self.reset_recognition();
                self.release_events += 1;
            }
        }
        valid
    }

    pub fn emergency_stop(&mut self) -> InputReleasePolicy {
        self.state = SystemState::EmergencyStop;
        self.reset_recognition();
        self.release_events += 1;
        InputReleasePolicy::ReleaseHeldInputs
    }

    pub fn process(&mut self, packet: &TrackingPacket) -> Vec<GestureEvent> {
        self.counters.packets_received += 1;
        let recoverable = self.state == SystemState::TrackingLost
            && packet.is_valid()
            && packet.state == TrackingState::Tracked
            && packet.hand_count() > 0
            && packet.hands.len() <= 2;
        if self.state != SystemState::Active && !recoverable {
            self.counters.packets_rejected_state += 1;
            return Vec::new();
        }
        if !packet.is_valid() {
            self.counters.packets_invalid += 1;
            self.state = SystemState::Error;
            self.reset_recognition();
            self.release_events += 1;
            return Vec::new();
        }
        if let Some(last) = self.last_packet_us {
            if packet.timestamp_us < last {
                self.counters.packets_non_monotonic += 1;
                self.state = SystemState::Error;
                self.reset_recognition();
                self.release_events += 1;
                return Vec::new();
            }
        }
        self.last_packet_us = Some(packet.timestamp_us);

        let count = packet.hand_count();
        if count == 0 || packet.state != TrackingState::Tracked || packet.hands.len() > 2 {
            self.counters.tracking_lost_packets += 1;
            let within_grace = self.config.tracking_lost_grace_us > 0
                && self.last_tracked_us.is_some_and(|last| {
                    packet.timestamp_us.saturating_sub(last) <= self.config.tracking_lost_grace_us
                });
            if within_grace {
                return Vec::new();
            }
            self.state = SystemState::TrackingLost;
            self.reset_recognition();
            self.release_events += 1;
            return Vec::new();
        }

        if self.state == SystemState::TrackingLost {
            self.state = SystemState::Active;
        }
        self.last_tracked_us = Some(packet.timestamp_us);
        self.counters.tracked_packets += 1;
        self.counters.static_evaluations += 1;
        self.counters.swipe_evaluations += 1;
        let mut events = self
            .static_classifier
            .update(&packet.hands, count, packet.timestamp_us);
        events.extend(
            self.swipe_detector
                .update(&packet.hands, count, packet.timestamp_us),
        );
        self.counters.events_emitted += events.len() as u64;
        events
    }

    pub fn reset_recognition(&mut self) {
        self.static_classifier.reset();
        self.swipe_detector.reset();
    }
}
