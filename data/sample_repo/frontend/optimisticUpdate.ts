/**
 * Client-side optimistic mutation helper with rollback snapshot on API failure.
 */
export interface OptimisticResult<T> {
  nextState: T;
  committed: boolean;
}

export async function applyOptimisticMutation<T>(
  currentState: T,
  optimisticTransform: (prev: T) => T,
  applyUi: (state: T) => void,
  remoteMutation: () => Promise<void>
): Promise<OptimisticResult<T>> {
  const snapshot = structuredClone(currentState);
  const predicted = optimisticTransform(currentState);
  applyUi(predicted);
  try {
    await remoteMutation();
    return { nextState: predicted, committed: true };
  } catch (err) {
    applyUi(snapshot);
    throw err;
  }
}
