// Makes a Unity clip from bake.py's <name>.unity.txt and proves that it arrived. Editor only. Tested in Unity 6.3 (6000.3). How to: references/unity.md
//
//   Import: a new .anim on YOUR character's bones, found by name. No .fbx in between: its units (hips 100 times too high) and Blender's bone axes (hands turned by 180 deg) never get in.
//   Replace: the same into a clip that is there already; its GUID stays, so nothing in the project loses it.
//   Check:  plays that .anim through an Animator on your character and compares every bone on every frame with the file; also the loop's seam and the feet on the floor.
//
// Run it from an Editor folder (call the two methods from a menu item of yours), or without touching the project through Unity's pipeline package:
//   unity command script run --file HumanoidClips.cs --entry HumanoidClips.Import --args '["C:/out/A_Walk.unity.txt","Assets/Hero.prefab","","Assets/Clips/A_Walk.anim",""]'
#if UNITY_EDITOR
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using UnityEditor;
using UnityEngine;
using UnityEngine.Animations;
using UnityEngine.Playables;

public static class HumanoidClips
{
    class Export
    {
        public bool loop; public float seconds;
        public List<(string name, float second)> events = new();
        public Dictionary<string, Vector3> rest = new();
        public List<(float second, List<(string name, Vector3 at, Quaternion turn)> bones)> frames = new();

        public static Export Read(string file)                                // plain lines, not JSON: JsonUtility hands back nothing for classes compiled in memory
        {
            var e = new Export();
            foreach (var line in File.ReadAllLines(file))
            {
                var w = line.Split('\t');
                float N(int i) => float.Parse(w[i], System.Globalization.CultureInfo.InvariantCulture);
                if (w[0] == "clip") { e.loop = w[2] == "loop"; e.seconds = N(3); }
                else if (w[0] == "event") e.events.Add((w[1], N(2)));
                else if (w[0] == "rest") e.rest[w[1]] = new Vector3(N(2), N(3), N(4));
                else if (w[0] == "frame") e.frames.Add((N(1), new()));
                else if (w[0] == "bone") e.frames[^1].bones.Add((w[1], new Vector3(N(2), N(3), N(4)), new Quaternion(N(5), N(6), N(7), N(8))));
            }
            return e;
        }
    }

    // export: bake.py's .unity.txt, anywhere on the disk. character: asset path of the prefab, its bones in the pose they were modelled in. player: name of the object in it that holds
    // the Animator in your game ("" = the prefab's own Animator); a clip bound from another object moves nothing and says nothing. output: the new .anim; an existing file is never
    // overwritten. eventFunction: the method your footstep script has (gets the event's name), "" = no events.
    public static string Import(string export, string character, string player, string output, string eventFunction) => Write(export, character, player, output, eventFunction, false);

    // A new version of a clip that is in the project: the same file and GUID, so every controller and prefab keeps it. eventFunction "" = the events it has stay as they are.
    public static string Replace(string export, string character, string player, string output, string eventFunction) => Write(export, character, player, output, eventFunction, true);

    static string Write(string export, string character, string player, string output, string eventFunction, bool replace)
    {
        if (EditorApplication.isPlaying) return "STOPPED: the editor is in Play mode";
        var old = AssetDatabase.LoadAssetAtPath<AnimationClip>(output);
        if (!replace && File.Exists(output)) return "STOPPED: " + output + " exists already (Replace writes a new version into it)";
        if (replace && old == null) return "STOPPED: there is no clip at " + output + " to replace";
        var side = Export.Read(export);
        var body = Body(character, player);
        try
        {
            var bones = Bones(body);
            var rest = bones.ToDictionary(b => b.Key, b => b.Value.rotation);
            var own = bones.ToDictionary(b => b.Key, b => b.Value.localPosition);
            var home = bones.ToDictionary(b => b.Key, b => b.Value.position);
            var names = side.frames[0].bones.Select(b => b.name).ToList();
            var mine = names.Where(bones.ContainsKey).OrderBy(n => Depth(bones[n])).ToList();         // parents first
            var turns = mine.ToDictionary(n => n, n => new List<Quaternion>());
            var places = mine.ToDictionary(n => n, n => new List<Vector3>());
            foreach (var f in side.frames)
            {
                var want = f.bones.ToDictionary(b => b.name);
                foreach (var n in mine)
                {
                    bones[n].SetPositionAndRotation(want[n].at, want[n].turn * rest[n]);
                    var q = bones[n].localRotation;
                    if (turns[n].Count > 0 && Quaternion.Dot(q, turns[n][^1]) < 0) q = new Quaternion(-q.x, -q.y, -q.z, -q.w);     // or it turns the long way round between two keys
                    turns[n].Add(q);
                    places[n].Add(bones[n].localPosition);
                }
            }
            var times = side.frames.Select(f => f.second).ToArray();
            var clip = new AnimationClip { name = Path.GetFileNameWithoutExtension(output), frameRate = Mathf.Round((times.Length - 1) / side.seconds) };
            var to = new List<EditorCurveBinding>();
            var curves = new List<AnimationCurve>();
            var moved = new List<string>();
            foreach (var n in mine)
            {
                string path = AnimationUtility.CalculateTransformPath(bones[n], body.transform);
                void Add(string what, Func<int, float> value) { to.Add(EditorCurveBinding.FloatCurve(path, typeof(Transform), what)); curves.Add(Curve(times, value, side.loop)); }
                for (int k = 0; k < 4; k++) { int j = k; Add("m_LocalRotation." + "xyzw"[j], i => turns[n][i][j]); }
                if (places[n].All(p => Vector3.Distance(p, places[n][0]) < .0002f)) continue;         // a bone that never leaves its place keeps the character's own: lengths stay his
                moved.Add(n);
                for (int k = 0; k < 3; k++) { int j = k; Add("m_LocalPosition." + "xyz"[j], i => places[n][i][j]); }
            }
            AnimationUtility.SetEditorCurves(clip, to.ToArray(), curves.ToArray());
            var s = AnimationUtility.GetAnimationClipSettings(clip);
            s.loopTime = side.loop;
            s.loopBlend = false;                                              // "Loop Pose" bends a clip that already closes, and the feet slide
            AnimationUtility.SetAnimationClipSettings(clip, s);
            if (eventFunction != "")
                AnimationUtility.SetAnimationEvents(clip, side.events.Select(e => new AnimationEvent
                    { functionName = eventFunction, stringParameter = e.name, time = e.second, messageOptions = SendMessageOptions.DontRequireReceiver }).ToArray());
            if (replace)
            {
                if (eventFunction == "") AnimationUtility.SetAnimationEvents(clip, AnimationUtility.GetAnimationEvents(old));
                clip.name = old.name;
                EditorUtility.CopySerialized(clip, old);
                UnityEngine.Object.DestroyImmediate(clip);
                clip = old;
                EditorUtility.SetDirty(clip);
            }
            else AssetDatabase.CreateAsset(clip, output);
            AssetDatabase.SaveAssetIfDirty(clip);                             // only this file: others may have unsaved assets open
            var lost = names.Where(n => !bones.ContainsKey(n)).ToList();
            var off = side.rest.Where(r => home.ContainsKey(r.Key)).Select(r => (r.Key, far: Vector3.Distance(r.Value, home[r.Key]))).OrderByDescending(x => x.far).First();
            return $"wrote {output}: {clip.length:F3} s of {side.seconds:F3}, {clip.frameRate} fps, loop {clip.isLooping}, {mine.Count} bones, {curves.Count} curves, bones that travel: {string.Join(", ", moved)}"
                + $"\nat rest this character and the one it was made on differ by {off.far * 100:F2} cm at most ({off.Key})" + (off.far > .01f ? "  <-- another body or another rest pose: look at hands and feet" : "")
                + (lost.Count > 0 ? "\nNOT on this character: " + string.Join(", ", lost) : "") + (Mathf.Abs(clip.length - side.seconds) > .002f ? "\nWRONG LENGTH" : "");
        }
        finally { UnityEngine.Object.DestroyImmediate(body); }
    }

    // Every frame a key, slopes from the neighbours; a value that never changes needs two keys.
    static AnimationCurve Curve(float[] t, Func<int, float> v, bool loop)
    {
        int n = t.Length;
        if (Enumerable.Range(0, n).All(i => Mathf.Abs(v(i) - v(0)) < 1e-6f)) return new AnimationCurve(new Keyframe(t[0], v(0), 0, 0), new Keyframe(t[n - 1], v(0), 0, 0));
        float Slope(int a, int b) => (v(b) - v(a)) / (t[b] - t[a]);
        float seam = (Slope(0, 1) + Slope(n - 2, n - 1)) / 2;
        if (loop && Mathf.Abs(v(0) - v(n - 1)) > .5f) seam = 0;               // the same turn written with the other sign
        return new AnimationCurve(Enumerable.Range(0, n).Select(i => { float s = i > 0 && i < n - 1 ? Slope(i - 1, i + 1) : loop ? seam : i == 0 ? Slope(0, 1) : Slope(n - 2, n - 1); return new Keyframe(t[i], v(i), s, s); }).ToArray());
    }

    static int Depth(Transform t) => t.parent == null ? 0 : 1 + Depth(t.parent);

    // speed: metres a second the game moves this clip at (0 = on the spot). feet: names of the two foot bones, "foot_l,foot_r".
    public static string Check(string anim, string character, string player, string export, float speed, string feet)
    {
        var clip = AssetDatabase.LoadAssetAtPath<AnimationClip>(anim);
        var side = Export.Read(export);
        var body = Body(character, player);
        var graph = PlayableGraph.Create("HumanoidClips");
        try
        {
            var log = new StringBuilder();
            var bones = Bones(body);
            var rest = bones.ToDictionary(b => b.Key, b => b.Value.rotation);
            var elsewhere = side.rest.Where(r => bones.ContainsKey(r.Key) && Vector3.Distance(r.Value, bones[r.Key].position) > .001f).Select(r => r.Key).ToHashSet();
            var play = AnimationClipPlayable.Create(graph, clip);
            graph.SetTimeUpdateMode(DirectorUpdateMode.Manual);
            AnimationPlayableOutput.Create(graph, "out", body.GetComponent<Animator>()).SetSourcePlayable(play);
            void At(double second) { play.SetTime(second); graph.Evaluate(0f); }

            float far = 0, turned = 0; string farAt = "", turnedAt = ""; int compared = 0; var missing = new HashSet<string>();
            foreach (var f in side.frames)
            {
                At(Math.Min(f.second, clip.length - 1e-5));
                foreach (var want in f.bones)
                {
                    if (!bones.TryGetValue(want.name, out var t)) { missing.Add(want.name); continue; }
                    float d = elsewhere.Contains(want.name) ? 0 : Vector3.Distance(t.position, want.at);
                    float a = Quaternion.Angle(t.rotation, want.turn * rest[want.name]);
                    compared++;
                    if (d > far) { far = d; farAt = $"{want.name} at {f.second:F2} s"; }
                    if (a > turned) { turned = a; turnedAt = $"{want.name} at {f.second:F2} s"; }
                }
            }
            bool good = far < .001f && turned < .5f && compared > 0 && missing.Count == 0;
            log.AppendLine($"{(good ? "ok   " : "WRONG")} {compared} bones compared at {side.frames.Count} frames: furthest {far * 100:F3} cm ({farAt}), most turned {turned:F3} deg ({turnedAt})");
            if (elsewhere.Count > 0) log.AppendLine("      only their turn compared, they sit elsewhere on this character at rest: " + string.Join(", ", elsewhere));
            if (missing.Count > 0) log.AppendLine("      not on this character: " + string.Join(", ", missing));

            if (side.loop)
            {
                At(0); var first = bones.ToDictionary(b => b.Key, b => (b.Value.position, b.Value.rotation));
                At(clip.length - 1e-5);
                float gap = bones.Max(b => Vector3.Distance(b.Value.position, first[b.Key].position)), twist = bones.Max(b => Quaternion.Angle(b.Value.rotation, first[b.Key].rotation));
                log.AppendLine($"{(gap < .001f && twist < .5f && clip.isLooping ? "ok   " : "WRONG")} loop's seam: {gap * 100:F3} cm, {twist:F3} deg, loops {clip.isLooping}");
            }
            foreach (var name in feet.Split(',').Where(n => bones.ContainsKey(n)))
            {
                // the ball of the foot (its first child) while it is within 1 cm of its lowest: how far does it creep over the floor when the game moves the body at `speed`?
                var ball = bones[name].childCount > 0 ? bones[name].GetChild(0) : bones[name];
                int n = Mathf.RoundToInt(clip.length * 120f);
                var path = new Vector3[n];
                for (int i = 0; i < n; i++) { At(i / 120.0); path[i] = ball.position + body.transform.forward * (speed * i / 120f); }
                float low = path.Min(p => p.y), worst = 0; int run = 0, longest = 0, start = 0;
                for (int i = 0; i < 2 * n; i++)                               // twice round, so a foot that stands across the seam counts whole
                {
                    if (path[i % n].y > low + .01f) { run = 0; continue; }
                    Vector3 p = path[i % n] + body.transform.forward * (speed * clip.length * (i / n));
                    if (run++ == 0) start = i;
                    Vector3 from = path[start % n] + body.transform.forward * (speed * clip.length * (start / n));
                    worst = Mathf.Max(worst, new Vector2(p.x - from.x, p.z - from.z).magnitude); longest = Mathf.Max(longest, Mathf.Min(run, n));
                }
                log.AppendLine($"{(worst < .01f ? "ok   " : "WRONG")} {ball.name}: stands {longest / 120f:F2} s, creeps {worst * 100:F2} cm at {speed:F2} m/s, lowest {low * 100:F2} cm over the floor");
            }
            return log.ToString();
        }
        finally { graph.Destroy(); UnityEngine.Object.DestroyImmediate(body); }
    }

    // A bare copy of the character's skeleton, at rest, under an object with an Animator: `player`, or where the prefab has its Animator. The clip's paths start below that object.
    static GameObject Body(string character, string player)
    {
        var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(character);
        var owner = player != "" ? prefab.GetComponentsInChildren<Transform>(true).First(t => t.name == player) : prefab.GetComponentInChildren<Animator>(true).transform;
        var body = UnityEngine.Object.Instantiate(owner.gameObject);
        body.hideFlags = HideFlags.HideAndDontSave;
        body.transform.SetPositionAndRotation(Vector3.zero, Quaternion.identity);
        foreach (var script in body.GetComponentsInChildren<MonoBehaviour>(true)) UnityEngine.Object.DestroyImmediate(script);
        foreach (var skin in body.GetComponentsInChildren<Renderer>(true)) skin.enabled = false;
        var animator = body.TryGetComponent<Animator>(out var a) ? a : body.AddComponent<Animator>();
        animator.runtimeAnimatorController = null;
        animator.applyRootMotion = false;
        animator.cullingMode = AnimatorCullingMode.AlwaysAnimate;             // or nothing moves while no camera sees it
        return body;
    }

    static Dictionary<string, Transform> Bones(GameObject body)
    {
        var all = new Dictionary<string, Transform>();
        foreach (var t in body.GetComponentsInChildren<Transform>(true)) if (t != body.transform) all.TryAdd(t.name, t);
        return all;
    }
}
#endif
