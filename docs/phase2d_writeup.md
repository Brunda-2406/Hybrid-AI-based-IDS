# Phase 2d: Dashboard & Live Attack Demonstration — Results

## Overview

Phases 2a to 2c produce detection signals and a shared risk-scoring
layer, but that work only becomes useful to an analyst when they can
watch events arrive, see how each one was scored, and tell which to deal
with first. Phase 2d provides this: a Streamlit dashboard over the
trained models and the scoring layer, plus a live-feed path that lets
attack events be sent from a separate device over the network and
detected as they arrive. A requirement from project review shaped this
phase. The system had to be demonstrated against attacks sent from a
physically separate machine, not only by replaying stored data.

## Design

The dashboard is built in two layers. A data and scoring layer
(`dashboard_data.py`) loads the trained models, scores events and reads
the saved evaluation results. It has no dependency on the user
interface, so it could be tested with plain Python before any UI existed.
The Streamlit application (`dashboard_app.py`) sits on top and handles
layout and interaction only. The application checks which model and data
artifacts exist and shows a clear message when one is missing instead of
failing, so it can be opened at any stage of the pipeline.

| Section | Purpose |
|---|---|
| Live Monitor | Scores events arriving from other devices in real time |
| Live Replay | Replays a stored window of events, scored in one batch and revealed one at a time |
| Overview | Severity distribution and counts for both detection paths |
| Model Performance | The cross-validated results from Phases 2a and 2b |
| Risk Scoring Explainer | Severity weights, the confidence-floor fix and the sensitivity findings from Phase 2c |
| Fusion Demo | Interactive version of the Phase 2c escalation example |

Model Performance is the only section that reports validated metrics.
The other sections demonstrate how the pipeline behaves, and the final
model they use was trained on the full dataset, so their scores should
not be read as generalization performance.

## The live detection path

Four small components make the live demonstration work. An attack
injector sends one or more events over HTTP. A receiver stamps each event
with its arrival time and source address and appends it to a log file.
The Live Monitor polls that file, scores each new event through the same
models and scoring functions used offline, and displays the result. A
phone page, served directly by the receiver, gives a device with only a
browser a set of buttons that send attacks.

Two decisions are worth stating. First, the events sent are real rows
sampled from the project's datasets, covering all seven network attack
classes and all four cloud-log anomaly types. The injector's only job is
delivery. It does not invent attacks, so what the dashboard scores is the
kind of pattern the models were trained on. Second, the receiver uses
only Python's standard library and a plain log file rather than a message
broker. That adds no installation burden, and the file can be inspected
after a session. It is adequate for a single-machine demonstration, with
the limits noted below.

## Triage: deciding what to look at first

The Live Monitor shows each event moving through four stages (attacker,
network or logs, detection model, risk score), a running risk chart that
rises and falls with the severity of what has arrived, and a panel that
names the highest-risk event seen in the session. The panel states a
recommended action for that severity, and adds a caution when the score
sits near a tier boundary, which carries the borderline flag from Phase
2c through to the user.

Because network flows and cloud-log events are scored on the same 0 to
100 scale, the panel can rank them against each other directly. This is
the practical benefit of building one shared scoring framework instead of
two separate alert lists.

In live testing on the trained models, the team sent a port scan, a
botnet and a web attack in turn. They scored 30.0 (Medium), 80.0
(Critical) and 60.0 (High). The risk chart followed those values, and the
priority panel stayed on the botnet when the lower-scoring web attack
arrived afterward. That is the intended behavior: a severe alert should
not be displaced by a milder one that happens to arrive later.

## Issues found and resolved

- **Browser requests blocked.** A web page posting to a different address
  is stopped by the browser unless the server answers a preliminary
  check. The receiver now answers that check and returns the required
  headers.
- **Fragile page transfer.** The first design had the phone page sent to
  the phone as a file, which some phones preview instead of running. The
  receiver now serves the page itself, so the phone only opens a web
  address and the page fills in the target address on its own.
- **Old events carrying over.** Real use showed that an earlier test's
  highest-scoring event stayed in the priority panel across sessions.
  A "Clear session history" control now resets the display. It moves the
  read position to the end of the log instead of deleting anything, so no
  data is lost and old events are not re-read.
- **Label type error.** Indexing the class-name list with a floating-point
  label raised an error. Labels are now converted to integers first.

## Verification

The application was tested using Streamlit's own testing framework, which
simulates navigating to every page and clicking buttons without a
browser. The Live Replay and Live Monitor loops ran to completion with no
exceptions. The receiver was tested for correct handling of the browser
preliminary check and of event posts. The served phone page was checked
for all 11 buttons and the automatic address fill, and a simulated button
tap was received and scored correctly. These checks ran in a build
environment using small stand-in datasets with the same structure as the
real ones. The final demonstration was then run on the team's real
trained models, and the end-to-end flow was confirmed working, including
events sent from a second device.

## Limitations

- **The demonstration shows mechanics, not generalization.** The final
  model trained on the full dataset, and the injector samples rows from
  that same data, so the model is typically fully confident. This is why
  live scores equal the severity weights (30, 60, 80). Real unseen
  traffic would produce lower confidences, where the confidence-floor fix
  from Phase 2c matters. Validated performance comes from the
  cross-validated results.
- **No authentication on the receiver.** Anyone on the network can post
  events to it. That is acceptable on a trusted lab network and would not
  be acceptable in deployment, where it would need authentication and
  encrypted transport.
- **Polling inside Streamlit's execution model.** The Live Monitor
  watches for a chosen duration and then stops, and must be restarted. It
  cannot be interrupted mid-loop.
- **The priority panel has no resolve step.** It shows the highest-scoring
  event in the session until the session is cleared. There is no way to
  mark an alert as handled.
- **No live cross-source corroboration.** Network and cloud-log events
  are scored independently and ranked together. The escalation rule from
  Phase 2c remains a worked example, because the two datasets share no
  entity key.
- **Flagged cloud events with no type mapping score as Low.** The type is
  inferred from the event type, and generic API-call events have no
  mapping, so an anomaly flagged on one is not surfaced as risky.
- **Network replay is not chronological.** The timestamp column was
  removed in Phase 1 as a leakage risk, so network flows replay in
  shuffled order. Only the cloud-log replay has real timestamps.

## Implications for the final report

This phase turns the earlier work into something an examiner can watch
working, which supports the project's central claim: detection alone is
not enough, and prioritization is what makes the output usable. The
limitations above should be stated plainly. Several of them, namely the
missing resolve step, the lack of authentication and the absence of live
cross-source corroboration, are natural future work, not omissions.
