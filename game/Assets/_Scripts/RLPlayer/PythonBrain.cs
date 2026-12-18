using UnityEngine;

/// <summary>
/// Mózg statku sterowany z zewnątrz (przez PythonBridge).
/// Trzyma ostatnią akcję i oddaje ją ShipInput co klatkę, aż przyjdzie nowa.
/// </summary>
public class PythonBrain : MonoBehaviour, IShipBrain
{
    private ShipControls current;

    /// <summary>
    /// turn: -1 = w lewo (przeciwnie do wskazówek zegara), +1 = w prawo.
    /// thrust: +1 = ciąg do przodu, -1 = hamowanie, 0 = dryf.
    /// </summary>
    public void SetAction(float turn, float thrust, bool shoot)
    {
        current.move = new Vector2(Mathf.Clamp(turn, -1f, 1f), Mathf.Clamp(thrust, -1f, 1f));
        current.shoot = shoot;
    }

    public void Clear()
    {
        current = default;
    }

    public ShipControls GetControls() => current;
}
