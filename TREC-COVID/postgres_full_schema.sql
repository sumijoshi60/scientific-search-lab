CREATE SCHEMA lab;
CREATE TABLE lab.papers (
    source_row integer NOT NULL UNIQUE,
    paper_id text PRIMARY KEY,
    title text NOT NULL,
    abstract text NOT NULL,
    search_vector tsvector GENERATED ALWAYS AS
        (to_tsvector('english', title || ' ' || abstract)) STORED
);

-- Normalize raw query text first; user punctuation is never executed as syntax.
-- OR accepts any surviving English lexeme; AND preserves the pilot's plain rule.
CREATE FUNCTION lab.make_query(input_text text, match_mode text)
RETURNS tsquery LANGUAGE plpgsql IMMUTABLE PARALLEL SAFE STRICT AS $$
DECLARE
    term text;
    piece tsquery;
    combined tsquery;
BEGIN
    IF match_mode = 'and' THEN
        RETURN plainto_tsquery('english', input_text);
    END IF;
    IF match_mode <> 'or' THEN
        RAISE EXCEPTION 'Unknown matching rule: %', match_mode;
    END IF;
    FOREACH term IN ARRAY tsvector_to_array(to_tsvector('english', input_text)) LOOP
        -- The tsvector formatter safely quotes a single already-normalized lexeme.
        piece := array_to_tsvector(ARRAY[term])::text::tsquery;
        IF combined IS NULL THEN combined := piece;
        ELSE combined := combined || piece;
        END IF;
    END LOOP;
    IF combined IS NULL THEN RETURN plainto_tsquery('english', ''); END IF;
    RETURN combined;
END;
$$;
