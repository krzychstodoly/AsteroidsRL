using UnityEngine;

[DefaultExecutionOrder(-100)]
public class ShipInput : MonoBehaviour
{
    [Header("AI")]
    [Tooltip("Komponent implementujący IShipBrain, który steruje statkiem. Puste = steruje człowiek.")]
    [SerializeField] private MonoBehaviour aiBrain;

    private PlayerInputActions actions;
    private IShipBrain brain;

    public Vector2 Move { get; private set; }
    public bool ShootHeld { get; private set; }
    public bool ShootPressed { get; private set; }
    public bool IsAiControlled => brain != null;
    public MonoBehaviour CurrentBrain => aiBrain;

    private void Awake()
    {
        actions = new PlayerInputActions();
        ResolveBrain();
    }

    private void OnEnable()
    {
        actions.Player.Enable();
    }

    private void OnDisable()
    {
        actions.Player.Disable();
    }

    /// <summary>Podmienia mózg w trakcie gry (null = z powrotem człowiek).</summary>
    public void SetBrain(MonoBehaviour newBrain)
    {
        aiBrain = newBrain;
        ResolveBrain();
    }

    private void ResolveBrain()
    {
        brain = aiBrain as IShipBrain;

        if (aiBrain != null && brain == null)
            Debug.LogError($"ShipInput: {aiBrain.GetType().Name} nie implementuje IShipBrain.", this);
    }

    private void Update()
    {
        if (brain != null)
        {
            ShipControls c = brain.GetControls();
            bool wasHeld = ShootHeld;

            Move = new Vector2(Mathf.Clamp(c.move.x, -1f, 1f), Mathf.Clamp(c.move.y, -1f, 1f));
            ShootHeld = c.shoot;
            ShootPressed = c.shoot && !wasHeld;
        }
        else
        {
            var shoot = actions.Player.Shoot;

            Move = actions.Player.Move.ReadValue<Vector2>();
            ShootHeld = shoot.IsPressed();
            ShootPressed = shoot.WasPressedThisFrame();
        }
    }

#if UNITY_EDITOR
    private void OnValidate()
    {
        if (aiBrain != null && !(aiBrain is IShipBrain))
        {
            Debug.LogWarning("AI Brain musi implementować IShipBrain.", this);
            aiBrain = null;
        }
    }
#endif
}