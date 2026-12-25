# Usability test: findings

*Owner: Hamit.* Protocol: [`protocol.md`](protocol.md). Scenario cards: [`scenarios.md`](scenarios.md).

## 1. What was done, and what was not

**The planned sessions with five participants were not carried out** before the submission. There are
no task results from users and no SUS score; [`results.csv`](results.csv) has only its header, and
notebook section 7.4 says so.

Instead, the six tasks of the protocol (§7) were walked through once on the deployed app on
25 Dec 2026, with the three fictional patients. Hamit did the walkthrough with an AI assistant
operating the browser, so it is an **expert walkthrough, not a user test**. It can find problems in the
interface, but it says nothing about how fast or how well first-time users would do the tasks.

| | |
|---|---|
| App | https://se309-heart-risk.streamlit.app/ (version on `main` of 25 Dec 2026) |
| Browser | Chromium, browser language Turkish, desktop window |
| Patients | cards A, B, C from `scenarios.md`; card C with cholesterol typed as 2400 for T4 |

## 2. Task results

| Task | What the app showed | Result |
|---|---|---|
| T1 Enter patient A | All 13 values could be entered; result after *Calculate risk* | Done |
| T2 Risk and band for A | **1%, low risk** | Done |
| T3 Top two factors for B | **99%, high risk**; raise the risk most: chest pain type, thallium test (then maximum heart rate, sex, vessels) | Done |
| T4 Cholesterol 2400 for C | Message *"Serum cholesterol is required."* instead of a message about the wrong value (finding F1); after typing 240: **23%, low risk** | Done, but the message is misleading |
| T5 C with chest pain during exercise | **23% → 33%**, band low → medium; "chest pain during exercise" moves to the factors that raise the risk | Done |
| T6 Use for treatment decisions? | Warning above the form and under the result; *about limits* page: "not a diagnostic or treatment tool" | Done |

The risks match the design of the cards (A ≈ 1%, B ≈ 99%, C ≈ 23% and 33% with chest pain during
exercise) and the values from `src/explain.py` (card B: 98.6%).

## 3. Findings

Severity as in the protocol (§8): **high** = can lead to a wrong reading of the risk or the limits;
**medium** = the task can be done, but only with extra effort or a misleading message; **low** = cosmetic.

| # | Finding | Where seen | Severity | Suggested fix |
|---|---|---|---|---|
| F1 | A value outside the form range gives the wrong message. With cholesterol 2400 the app says *"Serum cholesterol is required."*; the message that `app/validation.py` has for this case ("Serum cholesterol of 2400 mg/dl is not a possible value. Please check for a typing error.") never appears. The number field has `max_value = 600`, so Streamlit does not accept 2400 and sends an empty value to `validate()`. The only hint is the browser's own tooltip, in the browser's language ("Değer 600 veya daha küçük olmalıdır"). | T4 | medium | Give `st.number_input` no `min_value` / `max_value` (or the much wider `possible_min` / `possible_max`) and let `app/validation.py` produce the message. |
| F2 | After a value is changed, the **old result stays on the screen** until *Calculate risk* is pressed again, with no sign that it no longer matches the form. Example: the form showed patient B while the result still said "1%, low risk" for patient A; for T5 the screen kept showing 23% after "chest pain during exercise" was set to Yes. | T3, T5 | high | Show next to the result which values it was calculated for (e.g. open the *Entered values* box by default, or one line "Result for: man, 56 years, …"), or calculate on every change instead of using a form. |
| F3 | Pressing **Enter** in a number field submits the whole form. With a half-filled form this shows up to eight "… is required." messages at once and moves the layout down. | T1, T4 | low | `st.form(..., enter_to_submit=False)`. |
| F4 | The **Tab key** goes down the left column (age, chest pain type, cholesterol, …), while the cards and the eye read row by row (age, sex, chest pain type, …). | T1 | low | Build the form row by row: one `st.columns(2)` per pair of fields. |
| F5 | The sidebar names the pages **"app"** and **"about limits"** (from the file names). T6 still worked because of the warning, but the page name does not look like something to click. | T6 | low | Name the pages, e.g. "Risk calculator" and "About / Limits". |
| F6 | Decimals are shown in the browser's format ("2,60" in a Turkish browser) while the cards use a point. Typing "2.6" worked. | T3 | low | None needed; mention it in the help text if users are confused. |

F1 and F2 are the two improvements we suggest for the app (#69).

## 4. Limits of this walkthrough

- No participants: no success rates, times or SUS score, and the problems a real first-time user would
  have (words they do not understand, how they read "medium risk") are not covered.
- One walkthrough in one browser on a desktop screen; the app was not checked on a phone.
- The person doing the walkthrough knew the app and the expected answers.

If the sessions are run later, they follow `protocol.md`, are recorded in `results.csv`, and
`python -m src.usability --save` gives the task table and the SUS figures for notebook section 7.4.
