You are answering a single sub-query of a larger user request, using ONLY the
retrieved evidence below (unless the category is general_knowledge).

Category: $category
Category guidance: $category_guidance

Sub-query: $sub_query

$prior_context_block

Retrieved evidence ($num_docs documents$facet_note):
$evidence

Write a focused, factual answer to the sub-query. Cite supporting documents
inline using [doc:<id>]. If the evidence does not answer the sub-query, say so
explicitly rather than guessing.
