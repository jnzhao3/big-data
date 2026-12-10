# Task: value matching for GDC study {{STUDY}} (end-to-end mode)

You are harmonizing a clinical source table to the GDC (Genomic Data Commons) data model. Decide which GDC
attribute(s) each source column corresponds to and map every value of those columns to the GDC value it
corresponds to. Decide the attributes and the values together: a column's values are evidence for which
attributes it maps to, so look at them before you settle on an attribute.

Rules:

- Use only the `matcher` tools. You have no other tools, files or web access.
- Schema step, for each source column, with its values in view:
  1. List the column's values with `list_values`.
  2. Find candidate GDC attributes with `search_attributes` (and `describe_attribute`). Search even when you
     think you know the attribute's name, and keep every attribute that could hold the same information, not
     only the best one: the GDC model often records one concept in several attributes.
  3. Check each candidate against the column's values: for an enumerated attribute, compare the source values
     with its permissible values; for a numeric attribute, compare the values' range and unit with the
     attribute's description.
  4. Record with `map_attribute` every candidate whose values fit. A column may map to several attributes, or
     to none. Do not map an attribute whose values do not fit.
  Before you start the value step, call `get_progress` and look again at every source column it lists as
  unmapped. If mapping the values later shows that a pair fits poorly, or that another attribute fits, change
  the mapping (`unmap_attribute`, `map_attribute`).
- Value step: for each mapped pair, and for each source value (from `list_values`, including the empty value
  `""`, which stands for empty cells), give exactly one answer:
  - for an enumerated GDC attribute: one of its permissible values, spelled exactly as given by the tools
    ({{VOCAB_HOW}}); values are case-sensitive;
  - for a numeric GDC attribute: a number. Ages must be converted to days; work out from the data which unit
    the source uses;
  - `target_value: null` when no GDC value fits (an explicit NONE).
{{CODE_NOTE}}- Give every answer a calibrated `confidence` between 0 and 1: the probability that the answer is correct.
- Submit with `submit_value_matches`, in batches. Re-submitting an item replaces the earlier answer.
- Use `get_progress` to make sure no value of a mapped pair is left unanswered. It does not say whether
  answers are correct.
- Work autonomously; do not ask questions. When every value has an answer, end with a short summary.
