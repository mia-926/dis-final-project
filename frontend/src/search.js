//This file allows the python backend to be called to run the actual searchs
//It needs to be a python backend because the models need to run forward passes on the prompt

async function requestSearch(data, signal) {
    const response = await fetch("/api/search", {
        method: "POST",
        signal,
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(data)
    })
    if (!response.ok) {
        const error = response.headers.get("Content-Type")?.includes("application/json") ? await response.json() : {}
        throw new Error(error.error || "Could not search paintings. Check the Python search server.")
    }

    return response.json()
}

export function searchEmotionPaintings(emotion, topN = 100, signal, dataset = "wikiart") {
    return requestSearch({ emotion, topN, dataset }, signal)
}

export function searchPaintings(prompt, topN = 100, signal, dataset = "wikiart") {
    return requestSearch({ prompt, topN, dataset }, signal)
}
