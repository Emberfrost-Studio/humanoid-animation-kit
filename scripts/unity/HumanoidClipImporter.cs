// Put into an Editor folder. Sets sane import settings for every .fbx under FOLDER and writes the events of bake.py's .json onto the clips.
// Written against the documented editor API for Unity 6.3; NOT run as part of this kit's own tests. Read it before you trust it.
using System.Collections.Generic;
using System.IO;
using System.Text.RegularExpressions;
using UnityEditor;
using UnityEngine;

public class HumanoidClipImporter : AssetPostprocessor
{
    const string FOLDER = "/HumanoidClips/";                 // only files whose path holds this are touched

    void OnPreprocessModel()
    {
        if (!assetPath.Contains(FOLDER)) return;
        var m = (ModelImporter)assetImporter;
        m.useFileScale = true;
        m.globalScale = 1f;
        m.importCameras = m.importLights = false;
        // Generic keeps every bone exactly as authored. Humanoid retargets through muscles: hands leave the weapon by centimetres and feet slide, so use it only to share clips between
        // different skeletons, with foot and hand IK on, and check the contacts again.
        m.animationType = ModelImporterAnimationType.Generic;
        m.animationCompression = ModelImporterAnimationCompression.Off;   // key reduction rounds contacts off; switch on "Optimal" only after comparing hands and feet
        m.resampleCurves = true;
    }

    void OnPreprocessAnimation()
    {
        if (!assetPath.Contains(FOLDER)) return;
        var m = (ModelImporter)assetImporter;
        var side = Path.ChangeExtension(assetPath, ".json");
        var text = File.Exists(side) ? File.ReadAllText(side) : "";
        var clips = m.defaultClipAnimations;
        foreach (var c in clips)
        {
            var name = c.takeName.Contains("|") ? c.takeName.Substring(c.takeName.LastIndexOf('|') + 1) : c.takeName;
            c.name = name;
            var row = Regex.Match(text, "\"" + Regex.Escape(name) + "\":\\s*\\{(.*?)\"planted\"", RegexOptions.Singleline).Groups[1].Value;
            c.loopTime = Regex.IsMatch(row, "\"loop\":\\s*true");
            c.loopPose = false;                              // the clip already closes; Loop Pose bends it to close "better" and makes the feet slide
            c.keepOriginalOrientation = c.keepOriginalPositionY = c.keepOriginalPositionXZ = true;
            var seconds = Regex.Match(row, "\"seconds\":\\s*([\\d.]+)");
            var events = Regex.Match(row, "\"events\":\\s*\\{(.*?)\\}", RegexOptions.Singleline).Groups[1].Value;
            if (!seconds.Success) continue;
            var length = float.Parse(seconds.Groups[1].Value, System.Globalization.CultureInfo.InvariantCulture);
            var list = new List<AnimationEvent>();
            foreach (Match e in Regex.Matches(events, "\"([^\"]+)\":\\s*([\\d.]+)"))
                list.Add(new AnimationEvent                  // the importer wants the time as a share of the clip
                {
                    functionName = "OnClipEvent", stringParameter = e.Groups[1].Value, messageOptions = SendMessageOptions.DontRequireReceiver,
                    time = float.Parse(e.Groups[2].Value, System.Globalization.CultureInfo.InvariantCulture) / length
                });
            c.events = list.ToArray();
        }
        m.clipAnimations = clips;
    }
}
