import { ChatMistralAI } from "@langchain/mistralai";
import { config } from "dotenv";
import {
  HumanMessage,
  AIMessage,
  AIMessageChunk,
  SystemMessage,
  tool,
  createAgent,
} from "langchain";
import rl from "readline/promises";
import { tavily } from "@tavily/core";
import * as z from "zod";

config();

const tvly = tavily({ apiKey: process.env.TAVILY_API_KEY });

async function getLatestInformation({ query }) {
  const response = await tvly.search(query);

  const results = response.results;

  const content = results.map((result) => result.content).join("\n");
  return content;
}

const getLatestInformationTool = tool(getLatestInformation, {
  name: "getLatestInformation",
  description:
    "Get the latest information about India from the web. Use this tool when you need to provide up-to-date information about India.",
  schema: z.object({
    query: z.string().describe("The search query about India"),
  }),
});

const readline = rl.createInterface({
  input: process.stdin,
  output: process.stdout,
});

const model = new ChatMistralAI({
  model: "mistral-small-latest",
  apiKey: process.env.MISTRALAI_API_KEY,
});

const agent = createAgent({
  model,
  tools: [getLatestInformationTool],
});

const messages = [
  new SystemMessage(`You are a helpful assistant that provides information about the MistralAI model.
        current date is ${new Date().toLocaleDateString()}
    `),
];

while (true) {
  let userInput;
  try {
    userInput = await readline.question("\nYou: ");
  } catch (error) {
    if (error.code === "ERR_USE_AFTER_CLOSE") {
      break;
    }
    throw error;
  }

  messages.push(new HumanMessage(userInput));

  const stream = await agent.stream(
    {
      messages,
    },
    {
      streamMode: "messages",
    },
  );

  let aiResponse = "";

  for await (const [chunk] of stream) {
    if (chunk instanceof AIMessageChunk) {
      process.stdout.write(chunk.text);
      aiResponse += chunk.text;
    }
  }

  messages.push(new AIMessage(aiResponse));

  process.stdout.write("\n");
}

readline.close();
