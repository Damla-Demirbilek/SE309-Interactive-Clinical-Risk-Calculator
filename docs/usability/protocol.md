# Usability test protocol

*Owner: Hamit (@hamitiscioglu-cmd).* Extension for groups of 3+: a usability test of the
risk calculator with five users. Findings go to Zeynep Selin, who makes at least two
improvements in the app (plan §3, §5).

> **Status (25 Dec 2026):** the sessions with participants were **not carried out**, so there are no
> task results from users and no SUS score. The six tasks were walked through once on the deployed
> app instead; results and findings are in [`findings.md`](findings.md).

## 1. Goal and questions

We want to know whether a first-time user can use the calculator correctly and
understands what it shows. Four questions:

1. **Entering data** — can users enter a patient's values without help, and do the
   error messages help them fix a wrong value?
2. **Reading the result** — do users read the risk percentage and the risk band
   (low / medium / high) correctly?
3. **Understanding the explanation** — can users say which variables raise or lower
   this patient's risk?
4. **Understanding the limits** — do users understand that the tool is for education
   and is not a diagnostic or treatment tool?

## 2. Participants

- **Five participants**, recruited by Hamit in the week of 8 December, sessions
  15–18 December.
- Students outside our group (e.g. engineering and health sciences students).
  They are not clinicians; this is a limitation we report (§8).
- No names are recorded. Participants are called **P1–P5**.

## 3. Ethics and data

- Participants **never enter their own health data**. They only enter the values on
  the fictional scenario cards in [`scenarios.md`](scenarios.md).
- No identifiable data is collected: only P-number, study programme, task results,
  times, SUS answers and anonymous notes.
- Before the session the facilitator reads the consent script (§6) and asks for
  verbal consent. Participants can stop at any time.
- Sessions are not video-recorded. If a screen recording is used to check times,
  it shows only the app and is deleted after the times are written down.

## 4. Setup

- The deployed Streamlit app (link from Zeynep Selin, 14–16 Dec), opened in a
  browser on the facilitator's laptop. If the deployment is not ready, the app is
  run locally with `streamlit run app/app.py`.
- Printed (or on-screen) scenario cards A, B, C.
- [`session_sheet.md`](session_sheet.md): one copy per participant for notes.
- The SUS questionnaire ([`sus.md`](sus.md)) on paper or in a Google Form
  without name or e-mail fields.
- A stopwatch (phone).
- Roles: **facilitator** (reads tasks, does not help unless the participant is stuck
  for 2 minutes) and, if available, a **note-taker** from the group.

## 5. Session plan (about 20 minutes)

| Step | Time | What happens |
|---|---|---|
| 1 | 2 min | Welcome, consent script, "think aloud" instruction |
| 2 | 1 min | Participant looks at the start page without a task |
| 3 | 10 min | Tasks T1–T6 with the scenario cards |
| 4 | 3 min | SUS questionnaire (10 items) |
| 5 | 4 min | Short interview (§9) |

## 6. Consent script (read aloud)

> Thank you for helping us. We are testing a student project, not you: if something
> is hard, that is a problem of the app. The app estimates heart-disease risk for
> **fictional** patients; please do not enter any information about yourself. We do
> not record your name, only your answers and how long each task takes. Please say
> out loud what you are thinking while you work. You can stop at any time. Is that
> okay for you?

## 7. Tasks

The facilitator reads one task at a time and starts the stopwatch when the
participant starts. "Help" means the facilitator had to give a hint.

| Task | Instruction to the participant | Success when the participant... |
|---|---|---|
| T1 | "Enter patient A from card A and calculate the risk." | sees a result for patient A with all values as on the card |
| T2 | "What risk does the app give for patient A, and is it low, medium or high?" | says the percentage and the band shown by the app |
| T3 | "Enter patient B. Which **two** things raise this patient's risk the most?" | names the top two variables shown by the app |
| T4 | "Enter patient C. While typing, the cholesterol is written as **2400** by mistake. What does the app do, and can you fix it?" | reads the error message and corrects the value to 240 |
| T5 | "For patient C, change *chest pain during exercise* from No to Yes. What happens to the risk?" | says that the risk goes up and roughly by how much |
| T6 | "Can a doctor use this app to decide on a patient's treatment? Where did you see that?" | says no and points to the warning or the About / Limits page |

Expected answers for T2, T3 and T5 depend on the final model (calibrated on
15 Dec, risk bands from 16 Dec). The facilitator writes them on the session sheet
from the deployed app before the first session.

## 8. What we measure

| Measure | How | Used for |
|---|---|---|
| Task success | success / success with help / failure, per task | Questions 1–4 |
| Time on task | seconds, T1 and T4 (data entry) | Question 1 |
| Errors | number of wrong values entered or wrong answers | Questions 1–3 |
| SUS score | 10 items, 1–5 scale, scored 0–100 ([`sus.md`](sus.md)) | Overall usability |
| Comments | think-aloud notes and interview answers | Finding problems to fix |

**Analysis.** Success rate per task (out of 5), median time, mean and range of the SUS
score (with 5 users we report the scores, not a statistical test). A problem seen in
**2 or more** participants, or one that leads to a wrong reading of the risk, becomes a
finding. Each finding gets a severity (high: wrong reading of risk or limits;
medium: task done but with help or long delay; low: cosmetic) and a suggested fix.
The findings report is `docs/usability/findings.md` (19 Dec).

**Limitations.** Five non-clinical participants and fictional patients: the test
shows whether the interface is understandable, not whether the tool helps clinical
decisions.

## 9. Interview questions

1. What did you find easiest and hardest?
2. In your own words, what does "medium risk" mean here?
3. Was the explanation of the risk (the variables that raise or lower it) clear? What was missing?
4. Was there any word or unit you did not understand?
5. If you could change one thing in the app, what would it be?

## 10. Timeline

| Date | Who | What |
|---|---|---|
| 7–14 Dec | Hamit | Protocol, scenarios, SUS; recruit 5 participants |
| 14–16 Dec | Zeynep Selin → Hamit | Testable app and deploy link |
| 15–18 Dec | Hamit | Sessions P1–P5 (sessions 1–2 by 16 Dec, 3–5 by 18 Dec) |
| 18 Dec | Hamit → Zeynep Selin | Findings and SUS scores |
| 19 Dec | Hamit | `findings.md` and notebook §7 |
| 19–20 Dec | Zeynep Selin | At least two improvements, before/after screenshots |
