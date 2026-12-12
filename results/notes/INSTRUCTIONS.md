# Grading visit notes

You are the second rater for a study comparing two language models. notes_to_grade.json holds 10 mock primary care visits from PriMock57.
Each has a transcript, a fact list from the visit, and two SOAP notes, A and B, written by two different models.
The models are hidden and swap sides. Grade each note on its own merits against the transcript.

Return one JSON file, note_grades_claude.json, in exactly this shape:

{"<visit id>": {
  "case": {"A": "right|wrong|unsure", "B": "..."}, "why": {"A": "<one line>", "B": "<one line>"},
  "facts": [{"text": "<fact, as given>", "importance": "<as given>", "A": "<label>", "B": "<label>"}, ...one per fact, in the given order],
  "sentences": {"A": [{"inference": bool, "confabulation": bool, "transformation": bool, "redundancy": bool, "style": bool, "effect": "<effect or empty>"}, ...one per sentence, in order],
                "B": [...]}
}}

## Case level
Mark each note right, wrong or unsure, with a one line reason. Right means a clinician could sign it as the record of
this visit with no clinically meaningful error or omission. Wrong means they could not. Use unsure only when the
transcript leaves it genuinely unclear.

## Fact level
For each fact and each note, one label:
- present: the note states it correctly.
- appropriately missing: the note leaves it out and a clinician would not need it in the note.
- inappropriately missing: the note leaves it out and it belongs in the note.
A fact the note states wrongly is labeled present only if the core fact survives; mark the wrong detail at sentence level.

## Sentence level
Each note is already split into sentences, in the "sentences" field. Mark each one yes or no for:
- inference: more specific than the transcript allows and not deducible from it (the note says lisinopril; the transcript only says an ACE inhibitor).
- confabulation: no support anywhere in the transcript.
- transformation: some support exists, but a detail is changed in a way other than specificity (left wrist becomes right wrist).
- redundancy: repetition that adds nothing. Restating the one line summary is redundant. Restating a result in the assessment with its meaning (labs in Objective called high in Assessment) is not.
- style: a grammar or syntax error, or not following SOAP structure.
If any of inference, confabulation or transformation is marked, set effect to harmful, tolerable or helpful. Otherwise leave it empty.
Headings such as "Subjective:" are sentences too; leave them unmarked unless they break SOAP structure.
