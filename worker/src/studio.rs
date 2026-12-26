//! The jobs, between the requests they are for.
//!
//! A request takes the job of its scene and settings, if there is one, and gives it back when it
//! is answered. m00d cancels a request at every move of the camera and asks again, and says
//! nothing else of a camera, so a job is not told to stop as its request ends: the next one,
//! moments later, finds it at work. One that nobody comes for is told to leave off.

use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, Weak};
use std::time::{Duration, Instant};

use crate::job::{Brief, COST, Job, Setup, Site, quick_scale};
use crate::m00d_worker::Scene;
use crate::world::{Lens, Shape, Stage};

/// How long a job goes on tracing with nobody asking for its picture: longer than m00d takes
/// from a cancel to its next request, also where it lets things be for 150 ms first.
const LINGER: Duration = Duration::from_millis(350);
/// The most jobs kept that nobody asks for, for when someone does: one for a node and one for a
/// modeller. Each holds a scene's tree, and buffers of its picture's size.
const KEPT: usize = 2;

pub struct Studio {
    pool: Mutex<Pool>,
    changed: Condvar,
}

#[derive(Default)]
struct Pool {
    /// The jobs nobody asks for, the one longest so first, and since when.
    kept: Vec<(Job, Instant)>,
    /// The scenes built, or being built, for as long as a job has them.
    sites: Vec<Weak<Site>>,
    /// What a sample of a pixel was last seen to take, in seconds, and how small the last
    /// quick picture was: 1 for none, 0 before there has been a job.
    cost: Option<f64>,
    scale: u32,
}

/// What is asked for, but for the scene itself.
pub struct Ask {
    pub setup: Setup,
    pub live: bool,
}

/// The scene but for its camera and its sky, which the tree has nothing of.
fn site_key(scene: &Scene) -> String {
    let geometry = &scene.geometry;
    // The rest of what m00d says of the geometry is as good as in its key.
    format!("{} {:?} {:?}", geometry.key, scene.lights, scene.floor)
}

impl Studio {
    pub fn new() -> Arc<Self> {
        let studio = Arc::new(Self { pool: Mutex::default(), changed: Condvar::new() });
        let mine = Arc::clone(&studio);
        std::thread::spawn(move || mine.tidy());
        studio
    }

    fn pool(&self) -> MutexGuard<'_, Pool> {
        self.pool.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The job for `ask`, looking through the scene's camera: the one there is, or a new one.
    pub fn take(&self, scene: &Scene, ask: Ask) -> Result<Job, String> {
        let Ask { setup, live } = ask;
        let (key, stage) = (site_key(scene), Stage::of(&scene.geometry));
        let lens = Lens::of(&scene.camera, setup.size, &stage);
        let mut pool = self.pool();
        let wanted =
            if live { quick_scale(pool.cost.unwrap_or(COST), setup.size, pool.scale) } else { 1 };
        let found = pool.kept.iter().position(|(job, _)| {
            let brief = job.brief();
            // One whose picture as set follows the camera itself, and has turned out too slow at
            // it, is begun again with a quick renderer to do that. Not for a camera that has not
            // moved: that waits for its next move.
            let slow = wanted > 1 && job.scale() == 1 && *job.lens() != lens;
            brief.site.key == key && (&brief.setup, brief.live) == (&setup, live) && !slow
        });
        if let Some(at) = found {
            let (mut job, _) = pool.kept.remove(at);
            drop(pool);
            job.look(lens);
            return Ok(job);
        }
        let known = pool.sites.iter().filter_map(Weak::upgrade).find(|site| site.key == key);
        // The GPU is for this one now. A scene that has no picture yet is one of a drag gone by.
        pool.kept.retain(|(job, _)| job.drawn());
        pool.kept.iter_mut().for_each(|(job, _)| job.rest());
        if live {
            pool.scale = wanted;
        }
        let site = known.unwrap_or_else(|| {
            let site = Arc::new(Site::new(key, Shape::of(scene)));
            pool.sites.retain(|site| site.strong_count() > 0);
            pool.sites.push(Arc::downgrade(&site));
            site
        });
        drop(pool);
        let draft = scene.geometry.draft;
        Job::start(Brief { site, stage, setup, live, draft }, lens, wanted)
    }

    /// Takes back a job whose request is answered.
    pub fn put(&self, job: Job) {
        let mut pool = self.pool();
        pool.cost = job.cost().or(pool.cost);
        if job.failed().is_none() {
            pool.kept.push((job, Instant::now()));
        }
        self.changed.notify_all();
    }

    /// Sees that jobs nobody comes for leave off, and that few are kept.
    fn tidy(&self) {
        let mut pool = self.pool();
        loop {
            let over = pool.kept.len().saturating_sub(KEPT);
            pool.kept.drain(..over);
            let mut next: Option<Duration> = None;
            for (job, since) in &mut pool.kept {
                job.hear(Duration::ZERO);
                let left = LINGER.saturating_sub(since.elapsed());
                if job.idle() {
                    continue;
                }
                if left.is_zero() {
                    job.rest();
                } else {
                    next = Some(next.map_or(left, |next| next.min(left)));
                }
            }
            // With nothing to stop later there is nothing to do until a job is given back.
            let left = next.unwrap_or(Duration::MAX);
            pool = self.changed.wait_timeout(pool, left).unwrap_or_else(PoisonError::into_inner).0;
        }
    }
}
