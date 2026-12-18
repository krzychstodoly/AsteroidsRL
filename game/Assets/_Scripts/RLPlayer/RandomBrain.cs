using UnityEngine;

/// <summary>
/// Losowy "mózg" do testów: co chwilę wybiera nowe sterowanie i je trzyma.
/// Służy do sprawdzenia całego potoku (sterowanie, obserwacje, nagrody, reset)
/// oraz jako punkt odniesienia (baseline) dla algorytmów RL.
/// </summary>
public class RandomBrain : MonoBehaviour, IShipBrain
{
    [Tooltip("Jak długo trzymać wylosowaną akcję (sekundy). To odpowiednik 'frame skip' w RL.")]
    [SerializeField] private float holdTime = 0.3f;
    [Range(0f, 1f)][SerializeField] private float thrustChance = 0.7f;
    [Range(0f, 1f)][SerializeField] private float shootChance = 0.8f;

    private ShipControls current;
    private float timer;

    public ShipControls GetControls()
    {
        timer -= Time.deltaTime;
        if (timer <= 0f)
        {
            Pick();
            timer = holdTime;
        }
        return current;
    }

    private void Pick()
    {
        float turn = Random.Range(-1, 2); // -1, 0, 1
        float thrust = Random.value < thrustChance ? 1f : (Random.value < 0.5f ? 0f : -1f);

        current.move = new Vector2(turn, thrust);
        current.shoot = Random.value < shootChance;
    }
}