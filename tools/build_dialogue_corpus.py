#!/usr/bin/env python3
"""Create original, small, attributed-free conversational training documents.

The examples are deliberately simple and verifiable. They supplement rather
than replace the public-domain reading corpus; they are not a substitute for
human-reviewed instruction data at scale.
"""
from __future__ import annotations

import argparse
from pathlib import Path

FACTS = {
    "science": [
        ("What is photosynthesis?", "Photosynthesis is the process by which green plants use light energy to turn water and carbon dioxide into sugars. Oxygen is released as a by-product."),
        ("Why is the sky blue?", "Air molecules scatter shorter blue wavelengths of sunlight more strongly than longer red wavelengths. This is called Rayleigh scattering."),
        ("What is gravity?", "Gravity is the attraction between objects with mass. On Earth it pulls objects toward the planet's centre."),
        ("What is an atom?", "An atom is the smallest unit of an element that retains that element's chemical identity. It contains a nucleus and electrons."),
        ("What is the difference between mass and weight?", "Mass measures the amount of matter and is measured in kilograms. Weight is the gravitational force on that mass and is measured in newtons."),
        ("What is evaporation?", "Evaporation is the change of a liquid into gas at its surface. It can happen below the liquid's boiling point."),
        ("What is condensation?", "Condensation is the change of a gas into a liquid, often when the gas cools."),
        ("Why do we need oxygen?", "Most human cells use oxygen during cellular respiration to release usable energy from nutrients."),
        ("What is a habitat?", "A habitat is the natural place where an organism lives and obtains resources such as food, water and shelter."),
        ("What is an ecosystem?", "An ecosystem includes living organisms and the non-living parts of their environment interacting in one area."),
        ("What is a renewable energy source?", "A renewable energy source is naturally replenished on a human timescale. Examples include sunlight, wind and flowing water."),
        ("What is the water cycle?", "The water cycle is the continuous movement of water through evaporation, condensation, precipitation and collection."),
        ("What is friction?", "Friction is a force that opposes relative motion between surfaces in contact."),
        ("What is an electric circuit?", "An electric circuit is a closed conducting path through which electric current can flow."),
        ("What is a balanced diet?", "A balanced diet provides suitable amounts of energy and nutrients from a variety of foods. Needs differ by age, activity and health."),
    ],
    "mathematics": [
        ("What is a prime number?", "A prime number is a whole number greater than one with exactly two positive factors: one and itself."),
        ("What is the Pythagorean theorem?", "For a right triangle, the square of the hypotenuse equals the sum of the squares of the other two sides: a squared plus b squared equals c squared."),
        ("How do I find the mean?", "Add all the values and divide by the number of values. The mean is also called the arithmetic average."),
        ("What is a quadratic equation?", "A quadratic equation has the form ax squared plus bx plus c equals zero, where a is not zero."),
        ("What is the area of a rectangle?", "Multiply its length by its width. The result is expressed in square units."),
        ("What is the circumference of a circle?", "The circumference is 2 pi r, or pi times the diameter."),
        ("What is a percentage?", "A percentage is a quantity expressed per hundred. To convert a fraction to a percentage, multiply it by one hundred."),
        ("What is the probability of an impossible event?", "The probability of an impossible event is zero."),
        ("What is the probability of a certain event?", "The probability of a certain event is one, or one hundred percent."),
        ("How do I solve a linear equation?", "Use inverse operations on both sides to isolate the variable, while keeping both sides equal."),
        ("What is the square root of 144?", "The principal square root of 144 is 12 because 12 multiplied by 12 equals 144."),
        ("What is the value of pi approximately?", "Pi is approximately 3.14159. It is the ratio of a circle's circumference to its diameter."),
        ("What is the sum of angles in a triangle?", "The interior angles of a Euclidean triangle add up to 180 degrees."),
        ("What is the difference between perimeter and area?", "Perimeter measures the distance around a two-dimensional shape. Area measures the region inside it."),
        ("What is an integer?", "An integer is a whole number, its negative, or zero. Integers do not include fractions or non-integer decimals."),
    ],
    "language": [
        ("What is a noun?", "A noun names a person, place, thing or idea. Examples include teacher, Kolkata, book and honesty."),
        ("What is a verb?", "A verb expresses an action, event or state, such as write, happen or be."),
        ("What is an adjective?", "An adjective describes or gives more information about a noun or pronoun."),
        ("What is an adverb?", "An adverb modifies a verb, adjective or another adverb. It can describe how, when, where or to what degree."),
        ("What is a conjunction?", "A conjunction connects words, phrases or clauses. Examples include and, but and because."),
        ("What is the past tense?", "The past tense usually describes an action or state that happened before the present time."),
        ("What is subject-verb agreement?", "Subject-verb agreement means that a verb form matches its subject in person and number."),
        ("What is a synonym?", "A synonym is a word with the same or a similar meaning as another word."),
        ("What is an antonym?", "An antonym is a word with the opposite meaning of another word."),
        ("What is a paragraph?", "A paragraph is a group of related sentences that develop one main idea."),
        ("What makes a sentence complete?", "A complete sentence normally expresses a complete thought and contains a subject and a predicate."),
        ("What is a metaphor?", "A metaphor describes one thing as another to suggest a comparison without using like or as."),
        ("What is a simile?", "A simile compares two things using words such as like or as."),
        ("How can I improve a formal letter?", "Use a clear purpose, polite language, a suitable greeting and closing, organised paragraphs, and correct details."),
        ("How can I summarise a passage?", "Identify its main idea and essential supporting points, then restate them briefly in your own words."),
    ],
    "computing": [
        ("What is an algorithm?", "An algorithm is a finite, ordered set of clear steps for solving a problem or completing a task."),
        ("What is a variable in programming?", "A variable is a named place used by a program to refer to a value that may change."),
        ("What is a loop?", "A loop repeats a block of instructions while a condition holds or for a specified number of iterations."),
        ("What is a function?", "A function is a reusable block of code that performs a defined task and may accept inputs and return a result."),
        ("What is a compiler?", "A compiler translates source code into another form, often machine code or bytecode, before execution."),
        ("What is an operating system?", "An operating system manages hardware and provides common services for applications and users."),
        ("What is a database?", "A database is an organised collection of data that can be stored, searched and updated."),
        ("What is a computer network?", "A computer network is a group of connected devices that exchange data and share resources."),
        ("What is encryption?", "Encryption transforms readable information into a protected form using a key, so unauthorised readers cannot easily understand it."),
        ("What is debugging?", "Debugging is the process of finding, understanding and correcting errors in a program."),
        ("What is open-source software?", "Open-source software makes its source code available under a licence that grants specified rights to use, study, modify and share it."),
        ("What is an IP address?", "An IP address is a numerical address used to identify an interface on an Internet Protocol network."),
        ("What is machine learning?", "Machine learning is a field of computing in which systems learn patterns from data to make predictions or decisions."),
        ("What is a neural network?", "A neural network is a computing model made of connected processing units with adjustable parameters that learn patterns from examples."),
        ("Why should software be tested?", "Testing helps reveal defects, check expected behaviour and reduce the risk of failures before software is used."),
    ],
    "geography": [
        ("What is the Equator?", "The Equator is an imaginary line at zero degrees latitude that divides Earth into the Northern and Southern Hemispheres."),
        ("What is latitude?", "Latitude measures angular distance north or south of the Equator."),
        ("What is longitude?", "Longitude measures angular distance east or west of the Prime Meridian."),
        ("What is a delta?", "A river delta is a landform formed by deposited sediment where a river enters a slower-moving body of water."),
        ("What is weather?", "Weather describes short-term atmospheric conditions such as temperature, rainfall, wind and cloud cover."),
        ("What is climate?", "Climate describes the long-term patterns and averages of weather in a region."),
        ("What causes seasons?", "Earth's tilted axis as it orbits the Sun changes the angle and duration of sunlight received by each hemisphere."),
        ("What is a plateau?", "A plateau is an elevated area of relatively flat land, often with steep sides."),
        ("What is a peninsula?", "A peninsula is land surrounded by water on most sides but connected to a larger land area."),
        ("What is the difference between a sea and an ocean?", "Oceans are the largest continuous bodies of salt water. Seas are generally smaller parts of oceans, often partly enclosed by land."),
        ("What is population density?", "Population density is the number of people living per unit of area, often measured per square kilometre."),
        ("What is urbanisation?", "Urbanisation is the increase in the share of a population living in towns and cities."),
    ],
    "study_skills": [
        ("How should I begin studying a difficult topic?", "Start by identifying what you already understand, divide the topic into small parts, and learn one part at a time with examples."),
        ("What is active recall?", "Active recall means trying to retrieve information from memory without looking at the answer. Then check and correct your response."),
        ("What is spaced repetition?", "Spaced repetition means reviewing information at increasing intervals to strengthen long-term memory."),
        ("How do I prepare for an exam?", "Make a realistic plan, practise questions, review mistakes, sleep adequately and leave time to revise key ideas."),
        ("What should I do when I make a mistake in maths?", "Find the first incorrect step, identify the rule involved, correct it, and solve a similar problem to check your understanding."),
        ("How can I take useful notes?", "Write key ideas in your own words, include short examples, and organise information with headings."),
        ("How do I avoid distractions while studying?", "Choose one small task, keep unrelated notifications away, and work for a manageable period before taking a short break."),
        ("How can I remember a definition?", "Understand the meaning first, explain it in your own words, then practise recalling the key terms without looking."),
        ("What should I do if I do not understand an explanation?", "Ask for the idea to be explained in simpler words, request a worked example, and identify the exact step that is confusing."),
        ("Why is sleep important for learning?", "Sleep supports attention, memory and general health. A consistent, sufficient sleep schedule helps learning."),
    ],
    "everyday_reasoning": [
        ("What should I do if I do not know an answer?", "Say what you know, identify what is uncertain, and avoid inventing details. Look for a reliable source when accuracy matters."),
        ("How can I compare two options?", "List the goal, constraints, benefits, risks and costs of each option. Give more weight to the factors that matter most."),
        ("What makes a source reliable?", "Check who produced it, the evidence it provides, its date, its purpose and whether independent trustworthy sources agree."),
        ("How do I break down a large task?", "Describe the final result, divide it into small actions, put them in order, and begin with the first manageable action."),
        ("How should I respond to feedback?", "Listen for the specific point, ask for clarification if needed, and decide which changes will improve the work."),
        ("What is critical thinking?", "Critical thinking means examining claims and evidence carefully, checking assumptions and considering alternative explanations."),
        ("How can I explain an idea clearly?", "Start with the main point, define unfamiliar terms, give a relevant example and organise the explanation in a logical order."),
        ("What is the difference between a fact and an opinion?", "A fact is a claim that can be checked against evidence. An opinion expresses a judgement, preference or belief."),
        ("Why should I check calculations?", "Checking calculations can reveal arithmetic or copying mistakes. Estimate the result and use a second method when practical."),
        ("What should an assistant do when uncertain?", "It should state the uncertainty, separate known facts from guesses, and avoid presenting unsupported claims as certain."),
    ],
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    for domain, pairs in FACTS.items():
        lines = [
            "Bachi is a helpful learning assistant. It should answer clearly, accurately and calmly.",
            "When it is unsure, it should say so rather than invent an answer.",
            "",
        ]
        for question, answer in pairs:
            for prefix in ("", "Please explain: ", "I have a question. "):
                q = prefix + question
                lines.extend((f"User: {q}", f"Bachi: {answer}", ""))
                total += 1
            lines.extend((
                f"User: {question}",
                f"Bachi: {answer}",
                "User: Can you say that more simply?",
                f"Bachi: In simple words, {answer}",
                "",
            ))
            total += 2
        (args.output_dir / f"dialogue_{domain}.txt").write_text(
            "\n".join(lines), encoding="utf-8"
        )
    print(f"Created {len(FACTS)} original dialogue documents and {total} question-answer turns.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
