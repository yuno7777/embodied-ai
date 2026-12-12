//! Optional append-only replay deltas between the first checkpoint and completion.
use super::{
    Action, ControlStats, DecisionRecord, Event, Observation, Replay, RunRecord, WorldSnapshot,
};
use serde::{Deserialize, Serialize};
use std::{
    borrow::Cow,
    fs::{File, OpenOptions},
    io::{BufRead, BufReader, Write},
    path::Path,
};
use uuid::Uuid;

#[derive(Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Cursor {
    frames: usize,
    actions: usize,
    decisions: usize,
    events: usize,
    latencies: usize,
}
impl Cursor {
    pub(super) fn current(r: &RunRecord) -> Self {
        Self {
            frames: r.history.len(),
            actions: r.actions.len(),
            decisions: r.decisions.len(),
            events: r.env.events.len(),
            latencies: r.control.simulation_latency_us.len(),
        }
    }
}

#[derive(Serialize, Deserialize)]
struct Delta<'a> {
    run_id: Uuid,
    start: Cursor,
    timeline: Cow<'a, [WorldSnapshot]>,
    observations: Cow<'a, [Observation]>,
    actions: Cow<'a, [Action]>,
    decisions: Cow<'a, [DecisionRecord]>,
    events: Cow<'a, [Event]>,
    control: ControlStats,
}

pub(super) fn append(dir: &Path, r: &RunRecord, c: Cursor) -> Result<(), String> {
    let run_id = r.env.run_id;
    let control = r.control_since_index(std::time::Instant::now(), c.latencies);
    let delta = Delta {
        run_id,
        start: c,
        control,
        timeline: Cow::Borrowed(&r.history[c.frames..]),
        observations: Cow::Borrowed(&r.observations[c.frames..]),
        actions: Cow::Borrowed(&r.actions[c.actions..]),
        decisions: Cow::Borrowed(&r.decisions[c.decisions..]),
        events: Cow::Borrowed(&r.env.events[c.events..]),
    };
    let mut bytes = serde_json::to_vec(&delta).map_err(|e| e.to_string())?;
    bytes.push(b'\n');
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join(format!("{run_id}.delta.jsonl")))
        .map_err(|e| e.to_string())?;
    let before = file.metadata().map_err(|e| e.to_string())?.len();
    if let Err(err) = file.write_all(&bytes) {
        file.set_len(before).map_err(|e| e.to_string())?;
        return Err(err.to_string());
    }
    Ok(())
}

pub(super) fn recover(dir: &Path, mut replay: Replay) -> Option<Replay> {
    if replay.snapshot.done {
        return Some(replay);
    }
    let id = replay.snapshot.run_id;
    let file = match File::open(dir.join(format!("{id}.delta.jsonl"))) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Some(replay),
        Err(_) => return None,
    };
    let mut reader = BufReader::new(file);
    let mut line = Vec::new();
    loop {
        line.clear();
        reader.read_until(b'\n', &mut line).ok()?;
        // An interrupted final write has no commit delimiter.
        if line.last() != Some(&b'\n') {
            break;
        }
        let d: Delta<'static> = serde_json::from_slice(&line).ok()?;
        let expected = Cursor {
            frames: replay.timeline.len(),
            actions: replay.actions.len(),
            decisions: replay.decisions.len(),
            events: replay.events.len(),
            latencies: replay.control.simulation_latency_us.len(),
        };
        if d.start != expected
            || d.run_id != id
            || d.timeline.len() != d.observations.len()
            || d.timeline.len() != d.actions.len()
            || d.timeline.iter().any(|snap| snap.run_id != id)
            || d.observations.iter().any(|obs| obs.run_id != id)
        {
            return None;
        }
        replay.timeline.to_mut().extend(d.timeline.into_owned());
        replay
            .observations
            .to_mut()
            .extend(d.observations.into_owned());
        replay.events.to_mut().extend(d.events.into_owned());
        replay.decisions.to_mut().extend(d.decisions.into_owned());
        replay.actions.to_mut().extend(d.actions.into_owned());
        let mut latencies = replay.control.simulation_latency_us;
        replay.control = d.control;
        latencies.append(&mut replay.control.simulation_latency_us);
        replay.control.simulation_latency_us = latencies;
    }
    if let Some(last) = replay.timeline.last() {
        replay.snapshot = Cow::Owned(last.clone());
    }
    Some(replay)
}
