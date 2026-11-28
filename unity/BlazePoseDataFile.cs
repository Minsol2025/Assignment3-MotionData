
using System.Collections;
using System.Collections.Generic;
using System.IO;
using UnityEngine;
using UnityEditor;
using UnityEngine.SceneManagement;
using UnityEditor.SceneManagement;
using UnityEngine.TextCore.Text;
using UnityEngine.VFX;

public class BlazePoseDataFile : ScriptableObject
{
    public Actor Character;
    private bool file_exist = false;
    private float scale = 1.0f;

    private List<string> csvFileNameList = new List<string>();
    public int selectedData = 0;

    public Dictionary<int, List<Vector3>> frameDict;

    public void MotionCSVFile_Inspector(Actor _actor)
    {
        Character = _actor;

        EditorGUILayout.BeginHorizontal();
        GUILayout.Space(10);
        GUI.color = Color.white;
        EditorGUILayout.HelpBox("Motion CSV Loader", MessageType.None);
        EditorGUILayout.EndHorizontal();

        EditorGUILayout.BeginHorizontal();

        if (GUILayout.Button("CSV Loader: Load CSV File Directory"))
        {
            EditorApplication.delayCall += () =>
            {
                string dataPath = EditorUtility.OpenFolderPanel(
                    "CSV File Folder", "", "Assets"
                );

                Debug.Log(dataPath);
                file_exist = LoadCSVDirectory(dataPath, "*.csv");
            };
        }

        EditorGUILayout.EndHorizontal();

        EditorGUILayout.LabelField(
            "Select CSV Data",
            GUILayout.Width(120)
        );

        if (csvFileNameList.Count > 0)
        {
            EditorGUILayout.BeginHorizontal();

            int newIndex = EditorGUILayout.IntField(
                selectedData,
                GUILayout.Width(50)
            );

            if (newIndex != selectedData)
            {
                if (newIndex >= 0 &&
                    newIndex < csvFileNameList.Count)
                {
                    selectedData = newIndex;
                    GUI.FocusControl(null);
                }
                else
                {
                    Debug.LogWarning(
                        $"Invalid index {newIndex}."
                    );
                }
            }

            if (selectedData >= 0 &&
                selectedData < csvFileNameList.Count)
            {
                EditorGUILayout.LabelField(
                    "Selected File: " +
                    Path.GetFileName(
                        csvFileNameList[selectedData]
                    )
                );
            }

            EditorGUILayout.EndHorizontal();

            if (GUILayout.Button(
                "Import CSV",
                GUILayout.Width(150)))
            {
                ImportCSVData(selectedData, scale);
            }
        }
    }

    private bool LoadCSVDirectory(
        string path,
        string extension)
    {
        csvFileNameList.Clear();

        if (string.IsNullOrEmpty(path))
            return false;

        string[] files = Directory.GetFiles(
            path,
            extension
        );

        System.Array.Sort(
            files,
            System.StringComparer.Ordinal
        );

        foreach (var f in files)
        {
            csvFileNameList.Add(f);
        }

        selectedData = 0;

        return csvFileNameList.Count > 0;
    }

    public void ImportCSVData(
        int index,
        float scale)
    {
        if (index < 0 ||
            index >= csvFileNameList.Count)
            return;

        string filePath = csvFileNameList[index];

        Debug.Log(
            $"[CSV Loader] Importing: {filePath}"
        );

        try
        {
            string[] lines = File.ReadAllLines(filePath);

            frameDict =
                new Dictionary<int, List<Vector3>>();

            // Read motion data from CSV
            for (int i = 1; i < lines.Length; i++)
            {
                string line = lines[i].Trim();

                if (string.IsNullOrEmpty(line))
                    continue;

                string[] values = line.Split(',');

                if (values.Length < 6)
                    continue;

                int frame = int.Parse(values[0]);
                int landmark = int.Parse(values[1]);

                if (landmark < 0 || landmark >= 33)
                    continue;

                float x = float.Parse(
                    values[2],
                    System.Globalization.CultureInfo.InvariantCulture
                );

                float y = float.Parse(
                    values[3],
                    System.Globalization.CultureInfo.InvariantCulture
                );

                float z = float.Parse(
                    values[4],
                    System.Globalization.CultureInfo.InvariantCulture
                );

                Vector3 position = new Vector3(
                    x * scale,
                    y * scale,
                    z * scale
                );

                if (!frameDict.ContainsKey(frame))
                {
                    frameDict[frame] =
                        new List<Vector3>(
                            new Vector3[33]
                        );
                }

                frameDict[frame][landmark] =
                    position;
            }

            Debug.Log(
                $"Imported {frameDict.Count} frames of motion data"
            );

            if (frameDict.ContainsKey(0))
            {
                Vector3 first = frameDict[0][0];

                Debug.Log(
                    $"Frame 0 -> Landmark 0 = {first}"
                );
            }

            // Unity-side smoothing disabled.
            // Preserve the Python post-processing results.

            Debug.Log(
                "Unity smoothing disabled."
            );
        }
        catch (System.Exception e)
        {
            Debug.LogError(
                $"Failed to import CSV: {e.Message}"
            );
        }
    }
}
