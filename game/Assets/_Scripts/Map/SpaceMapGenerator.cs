using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Tilemaps;

public class SpaceMapGenerator : MonoBehaviour
{
    [Header("References")]
    [SerializeField] private Transform player;
    [SerializeField] private Tilemap levelTilemap;

    [Header("Tiles")]
    [Tooltip("Star_Tiles_0 ... Star_Tiles_6")]
    [SerializeField] private Sprite[] tileSprites;
    [Tooltip("Opcjonalne wagi (ta sama kolejność co sprite'y). Puste = każdy kafel równie często.")]
    [SerializeField] private float[] tileWeights;

    [Header("Chunks")]
    [Tooltip("Rozmiar chunka w komórkach.")]
    [SerializeField] private int chunkSize = 16;
    [Tooltip("Ile chunków wokół gracza ma istnieć (promień). Musi pokrywać widok kamery!")]
    [SerializeField] private int generateRadius = 2;
    [Tooltip("Chunki dalsze niż to są usuwane. Powinno być > generateRadius, żeby nie 'mrugało' na granicy.")]
    [SerializeField] private int unloadRadius = 4;
    [Tooltip("Limit generowanych chunków na klatkę (wygładza spadki FPS).")]
    [SerializeField] private int maxChunksPerFrame = 2;

    [Header("Randomness")]
    [SerializeField] private int seed = 12345;
    [SerializeField] private bool randomizeSeedOnStart = true;

    private readonly HashSet<Vector2Int> loadedChunks = new HashSet<Vector2Int>();
    private readonly List<Vector2Int> pendingChunks = new List<Vector2Int>();
    private readonly List<Vector2Int> toUnload = new List<Vector2Int>();

    private Tile[] tiles;
    private float[] cumulativeWeights;
    private float totalWeight;

    private TileBase[] chunkBuffer;
    private TileBase[] emptyBuffer;

    private Vector2Int lastPlayerChunk = new Vector2Int(int.MinValue, int.MinValue);

    private void Awake()
    {
        if (randomizeSeedOnStart)
            seed = Random.Range(int.MinValue / 2, int.MaxValue / 2);

        BuildTiles();
        BuildWeights();

        chunkBuffer = new TileBase[chunkSize * chunkSize];
        emptyBuffer = new TileBase[chunkSize * chunkSize];
    }

    private void Start()
    {
        if (player == null || levelTilemap == null || tiles.Length == 0)
        {
            Debug.LogError("SpaceMapGenerator: uzupełnij Player, Level Tilemap i Tile Sprites.", this);
            enabled = false;
            return;
        }

        RefreshChunks(force: true);
        while (pendingChunks.Count > 0)
            GenerateNextPending();
    }

    private void Update()
    {
        RefreshChunks(force: false);

        int budget = maxChunksPerFrame;
        while (budget-- > 0 && pendingChunks.Count > 0)
            GenerateNextPending();
    }

    private void OnDestroy()
    {
        if (tiles == null) return;
        foreach (Tile t in tiles)
            if (t != null) Destroy(t);
    }
    private void BuildTiles()
    {
        tiles = new Tile[tileSprites != null ? tileSprites.Length : 0];
        for (int i = 0; i < tiles.Length; i++)
        {
            Tile t = ScriptableObject.CreateInstance<Tile>();
            t.sprite = tileSprites[i];
            t.colliderType = Tile.ColliderType.None;
            tiles[i] = t;
        }
    }

    private void BuildWeights()
    {
        cumulativeWeights = new float[tiles.Length];
        bool useWeights = tileWeights != null && tileWeights.Length == tiles.Length;

        totalWeight = 0f;
        for (int i = 0; i < tiles.Length; i++)
        {
            totalWeight += useWeights ? Mathf.Max(0f, tileWeights[i]) : 1f;
            cumulativeWeights[i] = totalWeight;
        }

        if (totalWeight <= 0f)
        {
            for (int i = 0; i < tiles.Length; i++)
                cumulativeWeights[i] = i + 1;
            totalWeight = tiles.Length;
        }
    }

    private void RefreshChunks(bool force)
    {
        Vector3Int playerCell = levelTilemap.WorldToCell(player.position);
        Vector2Int playerChunk = CellToChunk(playerCell.x, playerCell.y);

        if (!force && playerChunk == lastPlayerChunk)
            return;

        lastPlayerChunk = playerChunk;

        toUnload.Clear();
        foreach (Vector2Int chunk in loadedChunks)
        {
            if (ChebyshevDistance(chunk, playerChunk) > unloadRadius)
                toUnload.Add(chunk);
        }
        foreach (Vector2Int chunk in toUnload)
            UnloadChunk(chunk);

        pendingChunks.Clear();
        for (int dx = -generateRadius; dx <= generateRadius; dx++)
        {
            for (int dy = -generateRadius; dy <= generateRadius; dy++)
            {
                Vector2Int chunk = new Vector2Int(playerChunk.x + dx, playerChunk.y + dy);
                if (!loadedChunks.Contains(chunk))
                    pendingChunks.Add(chunk);
            }
        }

        pendingChunks.Sort((a, b) =>
            SqrDistance(b, playerChunk).CompareTo(SqrDistance(a, playerChunk)));
    }

    private void GenerateNextPending()
    {
        int last = pendingChunks.Count - 1;
        Vector2Int chunk = pendingChunks[last];
        pendingChunks.RemoveAt(last);

        if (loadedChunks.Contains(chunk))
            return;

        GenerateChunk(chunk);
    }

    private void GenerateChunk(Vector2Int chunk)
    {
        int originX = chunk.x * chunkSize;
        int originY = chunk.y * chunkSize;

        int i = 0;
        for (int y = 0; y < chunkSize; y++)
        {
            for (int x = 0; x < chunkSize; x++)
            {
                chunkBuffer[i++] = PickTile(originX + x, originY + y);
            }
        }

        BoundsInt bounds = new BoundsInt(originX, originY, 0, chunkSize, chunkSize, 1);
        levelTilemap.SetTilesBlock(bounds, chunkBuffer);

        loadedChunks.Add(chunk);
    }

    private void UnloadChunk(Vector2Int chunk)
    {
        BoundsInt bounds = new BoundsInt(
            chunk.x * chunkSize, chunk.y * chunkSize, 0,
            chunkSize, chunkSize, 1);

        levelTilemap.SetTilesBlock(bounds, emptyBuffer);
        loadedChunks.Remove(chunk);
    }

    private TileBase PickTile(int cellX, int cellY)
    {
        float r = Hash01(cellX, cellY, seed) * totalWeight;

        for (int i = 0; i < cumulativeWeights.Length; i++)
        {
            if (r < cumulativeWeights[i])
                return tiles[i];
        }
        return tiles[tiles.Length - 1];
    }

    private static float Hash01(int x, int y, int seed)
    {
        unchecked
        {
            uint h = (uint)seed;
            h ^= (uint)x * 374761393u;
            h = (h << 13) | (h >> 19);
            h *= 1274126177u;
            h ^= (uint)y * 668265263u;
            h ^= h >> 15;
            h *= 2246822519u;
            h ^= h >> 13;
            h *= 3266489917u;
            h ^= h >> 16;
            return (h & 0xFFFFFFu) / (float)0x1000000;
        }
    }

    private Vector2Int CellToChunk(int cellX, int cellY)
    {
        return new Vector2Int(
            Mathf.FloorToInt((float)cellX / chunkSize),
            Mathf.FloorToInt((float)cellY / chunkSize));
    }

    private static int ChebyshevDistance(Vector2Int a, Vector2Int b)
    {
        return Mathf.Max(Mathf.Abs(a.x - b.x), Mathf.Abs(a.y - b.y));
    }

    private static int SqrDistance(Vector2Int a, Vector2Int b)
    {
        int dx = a.x - b.x;
        int dy = a.y - b.y;
        return dx * dx + dy * dy;
    }

#if UNITY_EDITOR
    private void OnValidate()
    {
        chunkSize = Mathf.Max(1, chunkSize);
        generateRadius = Mathf.Max(0, generateRadius);
        unloadRadius = Mathf.Max(generateRadius + 1, unloadRadius);
        maxChunksPerFrame = Mathf.Max(1, maxChunksPerFrame);
    }
#endif
}