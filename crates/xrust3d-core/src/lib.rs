pub mod alive;
pub mod ayudas;
pub mod coherence;
pub mod drawing;
pub mod flow;
pub mod motion;
pub mod paths;
pub mod plan;
pub mod presets;
pub mod speech;
pub mod time;

pub use ayudas::{
    compile_track, AnchorTrackFile, AyudasSpec, CaptionStyleSpec, CompiledCue, CompiledTrack,
    GradeSpec, RawCue,
};
pub use coherence::{audit_overlay_face_clearance, audit_scene_coherence, CoherenceIssue, CoherenceReport};
pub use paths::StudioPaths;
pub use plan::{compile_plan, compile_project, PlanSpec, SceneIr, ShotCut};
pub use time::{load_words, prepare_words, FrameRef, TimeResolver, WordTiming};

/// One render-only override shared with child processes that render embedded scenes.
pub fn clean_output() -> bool {
    std::env::var_os("XRUST3D_CLEAN").is_some_and(|s| s == "1")
}
