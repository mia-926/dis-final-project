import React, { useState } from "react"
import { searchEmotionPaintings } from "./search.js"
import useSearch from "./useSearch.js"
import PaintingResults from "./PaintingResults.jsx"

//This function allows for the CNN search
//It has a drop down for the emotions to pick from and activates the actual search

const emotions = ["amusement", "anger", "awe", "contentment", "disgust", "excitement", "fear", "sadness"]

export default function EmotionSearch({ dataset }) {
    const [emotion, setEmotion] = useState(emotions[0])
    const { paintings, query, loading, error, search } = useSearch((emotion, topN, signal) =>
        searchEmotionPaintings(emotion, topN, signal, dataset)
    )

    return (
        <section>
            <h1>CNN emotion search</h1>
            <form onSubmit={(event) => { event.preventDefault(); search(emotion) }}>
                <select aria-label="Emotion" value={emotion} onChange={(event) => {
                    setEmotion(event.target.value)
                    search(event.target.value)
                }}>
                    {emotions.map((label) => (
                        <option key={label} value={label}>{label}</option>
                    ))}
                </select>
                <button type="submit">Search</button>
            </form>
            {loading && <p role="status">Searching...</p>}
            {query && <h2>Top artworks for {query}</h2>}
            {error && <p role="alert">{error}</p>}
            {query && paintings.length === 0 && <p>No artworks found.</p>}
            <PaintingResults key={query} paintings={paintings} />
        </section>
    )
}
