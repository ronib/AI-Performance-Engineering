#!/usr/bin/env bash
# Fire 10 questions at the agent server to populate Langfuse traces.

AGENT_URL="http://localhost:8001/answer"

declare -a QUESTIONS=(
  "What is the coordinates location of the circuits for Australian grand prix?|formula_1"
  "List down Ajax's superpowers.|superhero"
  "List the top five schools by descending order from highest to lowest enrollment ages 5-17 with their NCES school ID.|california_schools"
  "What is the average number of crimes committed in 1995 in regions where the number exceeds 4000 and the region has accounts opened starting from 1997?|financial"
  "How many male clients in Hl.m. Praha district?|financial"
  "What is the average fastest lap time in seconds for Lewis Hamilton in all the Formula 1 races?|formula_1"
  "From race no. 50 to 100, how many finishers have been disqualified?|formula_1"
  "Calculate the difference of the total amount spent in all events by the Student Club in year 2019 and 2020.|student_club"
  "What is the complete address of the school with the lowest excellence rate? Indicate the Street City Zip and State.|california_schools"
  "Calculate the percentage of carcinogenic molecules which contain the Chlorine element.|toxicology"
)

for entry in "${QUESTIONS[@]}"; do
  question="${entry%|*}"
  db="${entry#*|}"
  echo "Firing: $question ($db)"
  curl -s -X POST "$AGENT_URL" \
    -H "Content-Type: application/json" \
    -d "{\"question\": \"$question\", \"db\": \"$db\", \"tags\": {\"phase\": \"4\", \"config\": \"baseline\"}}" | python3 -m json.tool | grep '"iterations"'
  echo ""
done

echo "Done. Check Langfuse at http://localhost:3001"
