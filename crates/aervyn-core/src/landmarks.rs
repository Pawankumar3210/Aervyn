pub const LANDMARK_COUNT: usize = 21;

pub const WRIST: usize = 0;
pub const THUMB_CMC: usize = 1;
pub const THUMB_MCP: usize = 2;
pub const THUMB_IP: usize = 3;
pub const THUMB_TIP: usize = 4;
pub const INDEX_MCP: usize = 5;
pub const INDEX_PIP: usize = 6;
pub const INDEX_DIP: usize = 7;
pub const INDEX_TIP: usize = 8;
pub const MIDDLE_MCP: usize = 9;
pub const MIDDLE_PIP: usize = 10;
pub const MIDDLE_DIP: usize = 11;
pub const MIDDLE_TIP: usize = 12;
pub const RING_MCP: usize = 13;
pub const RING_PIP: usize = 14;
pub const RING_DIP: usize = 15;
pub const RING_TIP: usize = 16;
pub const PINKY_MCP: usize = 17;
pub const PINKY_PIP: usize = 18;
pub const PINKY_DIP: usize = 19;
pub const PINKY_TIP: usize = 20;

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct NormalizedPoint {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl NormalizedPoint {
    pub fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    pub fn distance_2d(self, other: Self) -> f32 {
        let dx = self.x - other.x;
        let dy = self.y - other.y;
        (dx * dx + dy * dy).sqrt()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Handedness {
    Left,
    Right,
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackingState {
    NoHand,
    Tracked,
    TrackingLost,
    Unavailable,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HandFrame {
    pub hand_id: u32,
    pub handedness: Handedness,
    pub handedness_confidence: f32,
    pub landmarks: [NormalizedPoint; LANDMARK_COUNT],
    pub confidence: f32,
    pub tracking_state: TrackingState,
}

impl HandFrame {
    pub fn palm_size(&self) -> f32 {
        self.landmarks[WRIST].distance_2d(self.landmarks[MIDDLE_MCP])
    }

    pub fn palm_center(&self) -> NormalizedPoint {
        let ids = [WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP];
        let mut x = 0.0;
        let mut y = 0.0;
        let mut z = 0.0;
        for id in ids {
            x += self.landmarks[id].x;
            y += self.landmarks[id].y;
            z += self.landmarks[id].z;
        }
        let n = ids.len() as f32;
        NormalizedPoint::new(x / n, y / n, z / n)
    }

    fn joint_opposition(a: NormalizedPoint, joint: NormalizedPoint, b: NormalizedPoint) -> f32 {
        let v1x = a.x - joint.x;
        let v1y = a.y - joint.y;
        let v2x = b.x - joint.x;
        let v2y = b.y - joint.y;
        let n1 = (v1x * v1x + v1y * v1y).sqrt();
        let n2 = (v2x * v2x + v2y * v2y).sqrt();
        if n1 <= f32::EPSILON || n2 <= f32::EPSILON {
            return 0.0;
        }
        -((v1x * v2x + v1y * v2y) / (n1 * n2))
    }

    pub fn finger_extended(&self, mcp: usize, pip: usize, tip: usize) -> bool {
        let mcp_to_pip = self.landmarks[mcp].distance_2d(self.landmarks[pip]);
        let mcp_to_tip = self.landmarks[mcp].distance_2d(self.landmarks[tip]);
        let ratio = mcp_to_tip / mcp_to_pip.max(f32::EPSILON);
        let opposition = Self::joint_opposition(
            self.landmarks[mcp],
            self.landmarks[pip],
            self.landmarks[tip],
        );
        ratio > 1.35 && opposition > 0.75
    }

    pub fn thumb_extended(&self) -> bool {
        let anchor = self.landmarks[INDEX_MCP];
        let palm_reach = anchor.distance_2d(self.landmarks[THUMB_TIP])
            > anchor.distance_2d(self.landmarks[THUMB_IP]) * 1.08;
        let cmc_to_mcp = self.landmarks[THUMB_CMC].distance_2d(self.landmarks[THUMB_MCP]);
        let mcp_to_tip = self.landmarks[THUMB_MCP].distance_2d(self.landmarks[THUMB_TIP]);
        let ratio = mcp_to_tip / cmc_to_mcp.max(f32::EPSILON);
        let opposition = Self::joint_opposition(
            self.landmarks[THUMB_CMC],
            self.landmarks[THUMB_MCP],
            self.landmarks[THUMB_TIP],
        );
        palm_reach && ratio > 1.15 && opposition > 0.1
    }

    pub fn extended_fingers(&self) -> [bool; 5] {
        [
            self.thumb_extended(),
            self.finger_extended(INDEX_MCP, INDEX_PIP, INDEX_TIP),
            self.finger_extended(MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP),
            self.finger_extended(RING_MCP, RING_PIP, RING_TIP),
            self.finger_extended(PINKY_MCP, PINKY_PIP, PINKY_TIP),
        ]
    }

    pub fn pinch_ratio(&self) -> f32 {
        let palm = self.palm_size();
        if palm <= f32::EPSILON {
            return f32::MAX;
        }
        self.landmarks[THUMB_TIP].distance_2d(self.landmarks[INDEX_TIP]) / palm
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TrackingPacket {
    pub timestamp_us: u64,
    pub frame_width: u32,
    pub frame_height: u32,
    pub hands: Vec<HandFrame>,
    pub state: TrackingState,
}

impl TrackingPacket {
    pub fn is_valid(&self) -> bool {
        self.frame_width > 0
            && self.frame_height > 0
            && self.hands.iter().all(|h| {
                h.confidence.is_finite()
                    && (0.0..=1.0).contains(&h.confidence)
                    && h.handedness_confidence.is_finite()
            })
    }

    pub fn hand_count(&self) -> usize {
        self.hands
            .iter()
            .filter(|h| h.tracking_state == TrackingState::Tracked)
            .count()
    }
}
