/** Canonical Developer API IDs. Google's model catalog can include a models/ prefix. */
export function geminiDecisionModelId(model: string): 'gemini-decision-1' | 'gemini-decision-2' | undefined {
  const id = model.replace(/^models\//, '')
  return id === 'gemini-decision-1' || id === 'gemini-decision-2' ? id : undefined
}
