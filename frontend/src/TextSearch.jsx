import React, { useState } from "react"
import { searchPaintings } from "./search.js"
import useSearch from "./useSearch.js"
import PaintingResults from "./PaintingResults.jsx"

//This function allows for the LatentSpace search
//It takes in a prompt and adds it to the end of the phrase "This painting evokes a feeling of "
//It then passes this to the backend and returns the images in order of cosine similarity

export default function TextSearch({ dataset }) {
    const [searchPhrase, setSearchPhrase] = useState("")
    const { paintings, query, loading, error, search } = useSearch((phrase, topN, signal) =>
        searchPaintings("This painting evokes a feeling of " + phrase, topN, signal, dataset)
    )

    function handleSearch(event) {
        event.preventDefault()
        if (searchPhrase.trim()) search(searchPhrase.trim())
    }

    return (
        <section>
            <h1>Text search</h1>
            <form onSubmit={handleSearch}>
                <input
                    type="search"
                    aria-label="Search paintings by feeling"
                    placeholder="Enter a feeling"
                    value={searchPhrase}
                    onChange={(event) => setSearchPhrase(event.target.value)}
                />
                <button type="submit">Search</button>
            </form>
            {loading && <p role="status">Searching...</p>}
            {error && <p role="alert">{error}</p>}
            {query && <h2>Top artworks for {query}</h2>}
            {query && paintings.length === 0 && <p>No artworks found.</p>}
            <PaintingResults key={query} paintings={paintings} />
        </section>
    )
}
