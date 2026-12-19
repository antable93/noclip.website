let savedSpawnPoints: Record<string, number[]> = {};

export async function refreshSavedSpawnPoints(): Promise<void> {
    const response = await fetch('/__spawn-point');
    if (!response.ok)
        throw new Error(`Failed to load spawn points: ${response.status}`);
    savedSpawnPoints = await response.json();
}

export function getSavedSpawnPoint(sceneId: string): ReadonlyArray<number> | null {
    return savedSpawnPoints[sceneId] ?? null;
}

export function setSavedSpawnPoint(sceneId: string, matrix: number[]): void {
    savedSpawnPoints[sceneId] = matrix;
}
