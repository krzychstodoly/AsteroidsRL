using UnityEngine;

public struct ShipControls
{
    public Vector2 move;
    public bool shoot;
}

public interface IShipBrain
{
    ShipControls GetControls();
}