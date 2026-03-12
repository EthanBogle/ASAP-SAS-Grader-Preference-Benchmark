Important notes:

The grading_insturction_template.txt file contains the template that should be used for generating official persona responses.

It has the following components that need to be filled in for each task:
- [valid_scores]: A list of the valid scores (either 0, 1, 2 or 0, 1, 2, 3, depending on the task).
- [task]: A description of the task the student had to carry out.
- [rubric]: The provided rubric for grading the task, which may contain ambiguities.
- [grader_persona]: A complete specification of how to grade student work that applies unambiguously to all responses we have.
- [student_response]: The student response to be graded.

In each case, we fill the template by replacing the placeholders with the raw text of a file.
- [valid_scores]: valid_scores.txt
- [task]: task.txt
- [rubric]: rubric.txt
- [grader_persona]: personas/persona_#/grader_persona.txt, where # is replaced with the persona number (1 to num_personas)
- [student_response]: This is the only placeholder that isn't filled by blindly reading a text file.

NOTE: Task 10 requires an image as part of the prompt, so that [task] itself has a placeholder [experiment_setup_image]. This must be populated before processing.  In addition, because images cannot be part of the system instructions for Gemini 2.5 Flash Lite, task 10 treats all inputs as being part of the user term, with empty system instructions. This has minimal bearing on the model's behavior.