using UnityEngine;
public class SingleBlaster : Weapon
{
    protected override void Fire(Transform muzzle)
    {
        SpawnProjectile(muzzle.position, muzzle.rotation);
    }
}