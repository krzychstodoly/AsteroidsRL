using UnityEngine;

public class EffectLifetime : MonoBehaviour
{
    [Tooltip("Czas życia w sekundach. 0 = długość najdłuższego klipu z Animatora (automatycznie).")]
    [SerializeField] private float lifetime = 0f;
    [Tooltip("Czas życia, gdy nie ma Animatora i Lifetime = 0.")]
    [SerializeField] private float fallbackLifetime = 0.5f;
    [Tooltip("Losowy obrót w osi Z przy pojawieniu się (każda eksplozja wygląda trochę inaczej).")]
    [SerializeField] private bool randomRotation = true;

    private void Start()
    {
        if (randomRotation)
            transform.rotation = Quaternion.Euler(0f, 0f, Random.Range(0f, 360f));

        float t = lifetime > 0f ? lifetime : DetectAnimationLength();
        Destroy(gameObject, t);
    }

    private float DetectAnimationLength()
    {
        Animator animator = GetComponentInChildren<Animator>();
        if (animator != null && animator.runtimeAnimatorController != null)
        {
            float longest = 0f;
            foreach (AnimationClip clip in animator.runtimeAnimatorController.animationClips)
                longest = Mathf.Max(longest, clip.length);

            if (longest > 0f)
                return longest / Mathf.Max(0.01f, animator.speed);
        }

        return fallbackLifetime;
    }
}