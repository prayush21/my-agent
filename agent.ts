import {
  FunctionTool,
  LlmAgent,
  SequentialAgent,
  ParallelAgent,
  LoopAgent,
} from "@google/adk";
import { z } from "zod";
import type { CallbackContext, ToolContext } from "@google/adk";
import {
  GoogleGenAI,
  StyleReferenceImage,
  SubjectReferenceImage,
  SubjectReferenceType,
  type Content,
  type Image as GenAIImage,
  type Part,
  type ReferenceImage,
} from "@google/genai";
import { Buffer } from "node:buffer";
import { PNG } from "pngjs";

// ============================================================================
// Configuration
// ============================================================================

const GEMINI_MODEL = "gemini-2.5-flash";
const IMAGE_GEN_MODEL = "imagen-4.0-generate-001"; // Valid model for generateImages() in current API surface
const IMAGE_EDIT_MODEL = "imagen-3.0-capability-001"; // Vertex-only editImage model
const GEMINI_IMAGE_EDIT_MODEL =
  process.env.GEMINI_IMAGE_EDIT_MODEL ?? "gemini-3.1-flash-image-preview";
const useVertexFlagRaw =
  process.env.GOOGLE_GENAI_USE_VERTEX ??
  process.env.GOOGLE_GENAI_USE_VERTEXAI ??
  process.env.USE_VERTEX_AI;
const vertexRequested =
  typeof useVertexFlagRaw === "string" &&
  ["1", "true", "yes", "on"].includes(useVertexFlagRaw.toLowerCase());
const vertexProject =
  process.env.GOOGLE_CLOUD_PROJECT ?? process.env.VERTEX_PROJECT_ID;
const vertexLocation =
  process.env.GOOGLE_CLOUD_LOCATION ??
  process.env.VERTEX_LOCATION ??
  "us-central1";
const apiKey = process.env.GEMINI_API_KEY ?? process.env.GOOGLE_API_KEY;
const USE_VERTEX_AI = vertexRequested && Boolean(vertexProject);
const imageBackend = USE_VERTEX_AI
  ? "vertex-ai"
  : apiKey
    ? "google-ai-api-key"
    : vertexRequested
      ? "vertex-ai-misconfigured"
      : "unconfigured";
const imageBackendWarning =
  vertexRequested && !vertexProject && apiKey
    ? "Vertex AI was requested, but GOOGLE_CLOUD_PROJECT/VERTEX_PROJECT_ID is missing; using GEMINI_API_KEY/GOOGLE_API_KEY instead."
    : undefined;
const vertexGenaiClient = USE_VERTEX_AI
  ? new GoogleGenAI({
      vertexai: true,
      project: vertexProject,
      location: vertexLocation,
    })
  : null;
const apiKeyGenaiClient = apiKey ? new GoogleGenAI({ apiKey }) : null;
const genaiClient = vertexGenaiClient ?? apiKeyGenaiClient;
// Generate deterministic, non-empty mock PNGs so artifacts are always viewable.
const createMockPngBase64 = (prompt: string): string => {
  const width = 512;
  const height = 512;

  // Simple hash to vary the palette by prompt content.
  const hash = Array.from(prompt).reduce(
    (acc, ch) => (acc * 31 + ch.charCodeAt(0)) >>> 0,
    0xabcdef,
  );
  const baseR = (hash & 0xff0000) >> 16;
  const baseG = (hash & 0x00ff00) >> 8;
  const baseB = hash & 0x0000ff;

  const png = new PNG({ width, height });
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = (width * y + x) << 2;
      const gradient = Math.floor((255 * (x + y)) / (width + height));
      png.data[idx] = (baseR + gradient) % 256;
      png.data[idx + 1] = (baseG + gradient) % 256;
      png.data[idx + 2] = (baseB + gradient) % 256;
      png.data[idx + 3] = 255; // opaque
    }
  }

  const buf = PNG.sync.write(png);
  return buf.toString("base64");
};

// ============================================================================
// State Keys — used to pass data between agents via session state
// ============================================================================

const STATE = {
  // Input state (set by the user / before-agent callback)
  PRODUCT_DESCRIPTION: "product_description",
  ENVIRONMENT_DESCRIPTION: "environment_description",
  ENVIRONMENT_IMAGE_URI: "environment_image_uri",
  PRODUCT_IMAGE_URI: "product_image_uri",
  TEXTURE_IMAGE_URI: "texture_image_uri",
  ENVIRONMENT_IMAGE_ANALYSIS: "environment_image_analysis",
  PRODUCT_IMAGE_ANALYSIS: "product_image_analysis",
  TEXTURE_IMAGE_ANALYSIS: "texture_image_analysis",

  // Image generation output
  GENERATED_IMAGE_DESCRIPTION: "generated_image_description",
  GENERATED_IMAGE_VISUAL_ANALYSIS: "generated_image_visual_analysis",
  GENERATION_PROMPT: "generation_prompt",
  ITERATION_COUNT: "iteration_count",
  GENERATED_IMAGE_ARTIFACT_URI: "generated_image_artifact_uri",
  IMAGE_GENERATION_MODEL_USED: "image_generation_model_used",
  IMAGE_GENERATION_IS_MOCK: "image_generation_is_mock",
  IMAGE_GENERATION_ERROR: "image_generation_error",

  // Checker outputs
  LIGHTING_FEEDBACK: "lighting_feedback",
  TEXTURE_FEEDBACK: "texture_feedback",
  MEASUREMENTS_FEEDBACK: "measurements_feedback",
  CORNER_FEEDBACK: "corner_feedback",

  // Aggregated feedback
  ALL_CHECKS_PASSED: "all_checks_passed",
  AGGREGATED_FEEDBACK: "aggregated_feedback",

  // Design director output
  DESIGN_DIRECTOR_REVIEW: "design_director_review",
} as const;

// ============================================================================
// Helpers
// ============================================================================

type ParsedUserInput = {
  productDescription?: string;
  environmentDescription?: string;
};

const extractTextFromContent = (content?: Content): string => {
  if (!content?.parts?.length) return "";
  return content.parts
    .map((part) => ("text" in part && part.text ? part.text : ""))
    .filter(Boolean)
    .join("\n")
    .trim();
};

const parseUserText = (text: string): ParsedUserInput => {
  const parsed: ParsedUserInput = {};
  if (!text) return parsed;

  try {
    const jsonLike = JSON.parse(text);
    if (jsonLike && typeof jsonLike === "object") {
      parsed.productDescription =
        (jsonLike.product_description as string) ||
        (jsonLike.product as string) ||
        (jsonLike.productDescription as string);
      parsed.environmentDescription =
        (jsonLike.environment_description as string) ||
        (jsonLike.environment as string) ||
        (jsonLike.environmentDescription as string) ||
        (jsonLike.room as string);
    }
  } catch (_err) {
    // Ignore JSON parsing errors and fall back to regex/heuristics.
  }

  const productMatch = text.match(/product[^:]*:\s*([^\n]+)/i);
  const environmentMatch = text.match(/(environment|room)[^:]*:\s*([^\n]+)/i);

  if (!parsed.productDescription && productMatch?.[1]) {
    parsed.productDescription = productMatch[1].trim();
  }

  if (!parsed.environmentDescription && environmentMatch?.[2]) {
    parsed.environmentDescription = environmentMatch[2].trim();
  }

  if (!parsed.productDescription || !parsed.environmentDescription) {
    const paragraphs = text
      .split(/\n{2,}/)
      .map((p) => p.trim())
      .filter(Boolean);
    if (!parsed.productDescription && paragraphs[0]) {
      parsed.productDescription = paragraphs[0];
    }
    if (!parsed.environmentDescription && paragraphs.length > 1) {
      parsed.environmentDescription = paragraphs.slice(1).join("\n");
    }
  }

  if (!parsed.environmentDescription && parsed.productDescription) {
    parsed.environmentDescription = parsed.productDescription;
  }

  return parsed;
};

const isImagePart = (part: Part): boolean => {
  const mime = part.inlineData?.mimeType ?? part.fileData?.mimeType;
  return Boolean(mime?.startsWith("image/"));
};

const toArtifactFilename = (base: string, mimeType?: string): string => {
  const extension = (mimeType?.split("/")[1] || "bin").split(";")[0];
  return `${base}-${Date.now()}.${extension}`;
};

const savePartAsArtifact = async (
  context: {
    saveArtifact?: (filename: string, artifact: Part) => Promise<number>;
  },
  baseName: string,
  part: Part,
) => {
  if (!context?.saveArtifact) return undefined;
  const mimeType = part.inlineData?.mimeType ?? part.fileData?.mimeType;
  const filename = toArtifactFilename(baseName, mimeType);
  const version = await context.saveArtifact(filename, part);
  return { filename, version, uri: `${filename}?v=${version}`, part };
};

const parseArtifactUri = (
  uri?: string,
): { filename: string; version?: number } | undefined => {
  if (!uri) return undefined;
  const [filename, query] = uri.split("?");
  if (!filename) return undefined;

  const versionMatch = query?.match(/(?:^|&)v=(\d+)/);
  const parsedVersion = versionMatch ? Number(versionMatch[1]) : undefined;

  return {
    filename,
    version:
      parsedVersion !== undefined && Number.isFinite(parsedVersion)
        ? parsedVersion
        : undefined,
  };
};

const loadImageFromArtifactUri = async (
  context: {
    loadArtifact?: (
      filename: string,
      version?: number,
    ) => Promise<Part | undefined>;
  },
  artifactUri?: string,
): Promise<GenAIImage | undefined> => {
  if (!artifactUri || !context?.loadArtifact) return undefined;

  const parsed = parseArtifactUri(artifactUri);
  if (!parsed) return undefined;

  try {
    const loaded = await context.loadArtifact(parsed.filename, parsed.version);
    const inlineData = loaded?.inlineData;
    if (!inlineData?.data) return undefined;

    return {
      imageBytes: inlineData.data,
      mimeType: inlineData.mimeType ?? "image/png",
    };
  } catch (err) {
    console.warn(`Unable to load artifact image from URI: ${artifactUri}`, err);
    return undefined;
  }
};

const analyzeImagePart = async (
  part: Part,
  role: "environment" | "product" | "texture" | "generated",
): Promise<string> => {
  if (!isImagePart(part))
    return "No valid image content available for analysis.";

  if (!genaiClient) {
    if (role === "environment") {
      return "Environment image provided, but vision analysis is unavailable because no API key is configured.";
    }
    if (role === "product") {
      return "Product image provided, but vision analysis is unavailable because no API key is configured.";
    }
    if (role === "generated") {
      return "Generated image available, but vision analysis is unavailable because no API key is configured.";
    }
    return "Texture image provided, but vision analysis is unavailable because no API key is configured.";
  }

  const analysisPrompt =
    role === "environment"
      ? [
          "Analyze this room/environment reference image for an image-generation pipeline.",
          "Return concise, production-usable notes covering:",
          "1) Room type, architecture, and layout",
          "2) Existing furniture and visual style",
          "3) Lighting direction, intensity, and color temperature",
          "4) Camera perspective, horizon level, and depth cues",
          "5) Constraints to preserve so the room remains intact in generated renders",
          "Keep it factual and avoid speculation.",
        ].join("\n")
      : role === "product"
        ? [
            "Analyze this product reference image for an image-generation pipeline.",
            "Return concise, production-usable notes covering:",
            "1) Product type and key silhouette",
            "2) Materials, finishes, and colors",
            "3) Distinctive geometry, edges, and proportions",
            "4) Branding or notable visual markers",
            "5) Any constraints to preserve during generation",
            "Keep it factual and avoid speculation.",
          ].join("\n")
        : role === "generated"
          ? [
              "Analyze this generated composite image for quality-control evaluation in a product-in-environment pipeline.",
              "Return concise, evidence-based notes covering:",
              "1) Product placement validity relative to room geometry and intended location",
              "2) Product scale/proportion realism against surrounding objects",
              "3) Lighting and shadow consistency with the environment",
              "4) Material/texture realism and color fidelity",
              "5) Edge/corner quality, boundary artifacts, and contact points",
              "6) Any obvious visual defects that should trigger regeneration",
              "Focus only on what is visually observable in the image.",
            ].join("\n")
          : [
              "Analyze this texture/material reference image for an image-generation pipeline.",
              "Return concise, production-usable notes covering:",
              "1) Material category",
              "2) Pattern direction and scale",
              "3) Surface roughness, gloss/matte behavior",
              "4) Dominant and secondary tones",
              "5) Constraints to preserve in generated renders",
              "Keep it factual and avoid speculation.",
            ].join("\n");

  const imagePart: Part = part.inlineData
    ? {
        inlineData: {
          data: part.inlineData.data,
          mimeType: part.inlineData.mimeType,
        },
      }
    : {
        fileData: {
          fileUri: part.fileData?.fileUri,
          mimeType: part.fileData?.mimeType,
        },
      };

  try {
    const response = await genaiClient.models.generateContent({
      model: GEMINI_MODEL,
      contents: [
        {
          role: "user",
          parts: [{ text: analysisPrompt }, imagePart],
        },
      ],
    });

    const text = response.text?.trim();
    if (text) return text;
    return "Image analysis completed but returned no textual details.";
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    return `Image analysis failed: ${message}`;
  }
};

const seedStateFromUserInput = async (callbackContext: CallbackContext) => {
  const userContent = callbackContext.userContent;
  if (!userContent) return undefined;

  const text = extractTextFromContent(userContent);
  const parsed = parseUserText(text);

  const currentProduct = callbackContext.state.get<string>(
    STATE.PRODUCT_DESCRIPTION,
  );
  const currentEnvironment = callbackContext.state.get<string>(
    STATE.ENVIRONMENT_DESCRIPTION,
  );

  if (!currentProduct && parsed.productDescription) {
    callbackContext.state.set(
      STATE.PRODUCT_DESCRIPTION,
      parsed.productDescription,
    );
  }
  if (!currentEnvironment && parsed.environmentDescription) {
    callbackContext.state.set(
      STATE.ENVIRONMENT_DESCRIPTION,
      parsed.environmentDescription,
    );
  }

  if (!callbackContext.state.get<string>(STATE.PRODUCT_DESCRIPTION) && text) {
    callbackContext.state.set(STATE.PRODUCT_DESCRIPTION, text);
  }

  if (
    !callbackContext.state.get<string>(STATE.ENVIRONMENT_DESCRIPTION) &&
    text
  ) {
    callbackContext.state.set(STATE.ENVIRONMENT_DESCRIPTION, text);
  }

  const imageParts = (userContent.parts ?? []).filter(isImagePart);

  // Mapping convention for multiple uploads:
  // - 2+ images: [0] environment/room, [1] product, [2] optional texture
  // - 1 image: treat as product-only (backward-compatible behavior)
  const environmentImagePart =
    imageParts.length >= 2 ? imageParts[0] : undefined;
  const productImagePart =
    imageParts.length >= 2 ? imageParts[1] : imageParts[0];
  const textureImagePart = imageParts.length >= 3 ? imageParts[2] : undefined;

  if (
    !callbackContext.state.get<string>(STATE.ENVIRONMENT_IMAGE_URI) &&
    environmentImagePart
  ) {
    const saved = await savePartAsArtifact(
      callbackContext,
      "environment-image",
      environmentImagePart,
    );
    if (saved?.uri) {
      callbackContext.state.set(STATE.ENVIRONMENT_IMAGE_URI, saved.uri);
    }

    if (!callbackContext.state.get<string>(STATE.ENVIRONMENT_IMAGE_ANALYSIS)) {
      const analysis = await analyzeImagePart(
        environmentImagePart,
        "environment",
      );
      callbackContext.state.set(STATE.ENVIRONMENT_IMAGE_ANALYSIS, analysis);
    }
  }

  if (
    !callbackContext.state.get<string>(STATE.PRODUCT_IMAGE_URI) &&
    productImagePart
  ) {
    const saved = await savePartAsArtifact(
      callbackContext,
      "product-image",
      productImagePart,
    );
    if (saved?.uri) {
      callbackContext.state.set(STATE.PRODUCT_IMAGE_URI, saved.uri);
    }

    if (!callbackContext.state.get<string>(STATE.PRODUCT_IMAGE_ANALYSIS)) {
      const analysis = await analyzeImagePart(productImagePart, "product");
      callbackContext.state.set(STATE.PRODUCT_IMAGE_ANALYSIS, analysis);
    }
  }

  if (
    !callbackContext.state.get<string>(STATE.TEXTURE_IMAGE_URI) &&
    textureImagePart
  ) {
    const saved = await savePartAsArtifact(
      callbackContext,
      "texture-image",
      textureImagePart,
    );
    if (saved?.uri) {
      callbackContext.state.set(STATE.TEXTURE_IMAGE_URI, saved.uri);
    }

    if (!callbackContext.state.get<string>(STATE.TEXTURE_IMAGE_ANALYSIS)) {
      const analysis = await analyzeImagePart(textureImagePart, "texture");
      callbackContext.state.set(STATE.TEXTURE_IMAGE_ANALYSIS, analysis);
    }
  }

  return undefined;
};

// ============================================================================
// Tools
// ============================================================================

/**
 * Tool to exit the quality-control loop when all checks pass.
 * When called, it sets `escalate = true` on the event actions, which signals
 * the LoopAgent to stop iterating.
 */
const exitLoop = new FunctionTool({
  name: "exit_loop",
  description:
    "Call this function ONLY when ALL quality checks have PASSED, signaling the iterative refinement loop should end.",
  execute: (_input: string, toolContext?: ToolContext) => {
    if (toolContext) {
      toolContext.actions.escalate = true;
      toolContext.actions.skipSummarization = true;
    }
    return {
      status: "loop_exited",
      message: "All quality checks passed. Exiting refinement loop.",
    };
  },
});

/**
 * Tool to stop the remaining root pipeline when downstream review should be
 * skipped (for example, when generation used a mock fallback image).
 */
const stopPipeline = new FunctionTool({
  name: "stop_pipeline",
  description:
    "Call this function to stop the remaining pipeline execution when preconditions for downstream stages are not met.",
  execute: (_input: string, toolContext?: ToolContext) => {
    if (toolContext) {
      toolContext.actions.escalate = true;
      toolContext.actions.skipSummarization = true;
    }
    return {
      status: "pipeline_stopped",
      message:
        "Pipeline stopped because final review preconditions were not met.",
    };
  },
});

/**
 * Tool that simulates image generation.
 * In production, this would call Google's Imagen API or Gemini's native
 * image generation endpoint to create a product-in-environment rendering.
 */
const generateProductImageParams = z.object({
  prompt: z
    .string()
    .describe(
      "A detailed image-generation prompt describing the product, its placement, the environment/room, " +
        "lighting conditions, material texture details, and any corrections from prior feedback.",
    ),
  product_description: z
    .string()
    .optional()
    .describe("Original product description from user input/state."),
  environment_description: z
    .string()
    .optional()
    .describe("Original environment/room description from user input/state."),
  environment_image_uri: z
    .string()
    .optional()
    .describe("URI or path to the reference room/environment image."),
  product_image_uri: z
    .string()
    .optional()
    .describe("URI or path to the reference product image."),
  texture_image_uri: z
    .string()
    .optional()
    .describe("URI or path to the optional material texture reference image."),
  environment_image_analysis: z
    .string()
    .optional()
    .describe(
      "Structured visual summary extracted from the environment/room reference image.",
    ),
  product_image_analysis: z
    .string()
    .optional()
    .describe(
      "Structured visual summary extracted from the product reference image.",
    ),
  texture_image_analysis: z
    .string()
    .optional()
    .describe(
      "Structured visual summary extracted from the texture reference image.",
    ),
  previous_feedback: z
    .string()
    .optional()
    .describe(
      "Aggregated feedback from checker agents from the previous iteration, if any.",
    ),
});

const generateProductImage = new FunctionTool({
  name: "generate_product_image",
  description:
    "You are a photorealistic rendering artist" +
    "Image 1: The room background." +
    "Image 2: The isolated product." +
    "Image 3 (optional): Product material texture close-up." +
    "Realistically place the product into the room scene based on the user's placement instruction." +
    "Pay close attention to scale, lighting, shadows, and perspective to make it look completely natural as if it was photographed in the room." +
    "The output should be only the final, combined image." +
    "Provide a detailed prompt describing the product, its material texture, and the environment. " +
    "Optionally include feedback from previous iterations to improve the result.",
  parameters: generateProductImageParams as unknown as object,
  execute: async (input: unknown, toolContext?: ToolContext) => {
    const {
      prompt,
      product_description,
      environment_description,
      environment_image_uri,
      product_image_uri,
      texture_image_uri,
      environment_image_analysis,
      product_image_analysis,
      texture_image_analysis,
      previous_feedback,
    } = input as z.infer<typeof generateProductImageParams>;

    const stateEnvironmentImageUri = toolContext?.state.get<string>(
      STATE.ENVIRONMENT_IMAGE_URI,
    );
    const stateProductImageUri = toolContext?.state.get<string>(
      STATE.PRODUCT_IMAGE_URI,
    );
    const stateTextureImageUri = toolContext?.state.get<string>(
      STATE.TEXTURE_IMAGE_URI,
    );

    // Prefer URIs saved in state artifacts over model-synthesized placeholders.
    const effectiveEnvironmentImageUri =
      stateEnvironmentImageUri ?? environment_image_uri;
    const effectiveProductImageUri = stateProductImageUri ?? product_image_uri;
    const effectiveTextureImageUri = stateTextureImageUri ?? texture_image_uri;

    const stateEnvironmentImageAnalysis = toolContext?.state.get<string>(
      STATE.ENVIRONMENT_IMAGE_ANALYSIS,
    );
    const stateProductImageAnalysis = toolContext?.state.get<string>(
      STATE.PRODUCT_IMAGE_ANALYSIS,
    );
    const stateTextureImageAnalysis = toolContext?.state.get<string>(
      STATE.TEXTURE_IMAGE_ANALYSIS,
    );

    const effectiveEnvironmentImageAnalysis =
      stateEnvironmentImageAnalysis ?? environment_image_analysis;
    const effectiveProductImageAnalysis =
      stateProductImageAnalysis ?? product_image_analysis;
    const effectiveTextureImageAnalysis =
      stateTextureImageAnalysis ?? texture_image_analysis;
    // -----------------------------------------------------------------
    // PRODUCTION INTEGRATION POINT
    // -----------------------------------------------------------------
    // Replace this mock with an actual call to:
    //   - Google Imagen 3 API  (ai.google.dev)
    //   - Gemini 2.0 Flash native image generation
    //   - Vertex AI Imagen endpoint
    //
    // Example (pseudo-code):
    //   const genai = new GoogleGenAI({ apiKey: process.env.GOOGLE_API_KEY });
    //   const response = await genai.models.generateImages({
    //     model: 'imagen-4.0-generate-001',
    //     prompt,
    //     config: { numberOfImages: 1, outputMimeType: 'image/png' },
    //   });
    //   const imageBytes = response.generatedImages[0].image.imageBytes;
    //   // Save as artifact via toolContext.saveArtifact(...)
    // -----------------------------------------------------------------

    const iteration =
      toolContext?.state.get<number>(STATE.ITERATION_COUNT, 0) ?? 0;
    toolContext?.state.set(STATE.ITERATION_COUNT, iteration + 1);

    const analysisHints = [
      effectiveEnvironmentImageAnalysis
        ? `Environment image analysis:\n${effectiveEnvironmentImageAnalysis}`
        : "",
      effectiveProductImageAnalysis
        ? `Product image analysis:\n${effectiveProductImageAnalysis}`
        : "",
      effectiveTextureImageAnalysis
        ? `Texture image analysis:\n${effectiveTextureImageAnalysis}`
        : "",
    ]
      .filter(Boolean)
      .join("\n\n");

    const placementSignalText = [
      prompt,
      product_description,
      effectiveProductImageAnalysis,
    ]
      .filter(Boolean)
      .join("\n");

    const environmentSignalText = [
      prompt,
      environment_description,
      effectiveEnvironmentImageAnalysis,
    ]
      .filter(Boolean)
      .join("\n");

    const isWindowCoveringProduct =
      /\b(blinds?|window\s*shades?|roller\s*shades?|roman\s*shades?|venetian\s*blinds?|curtains?|drapes?)\b/i.test(
        placementSignalText,
      );
    const environmentHasWindowSignal =
      /\b(window|windows|window\s*opening|bay\s*window|sliding\s*door)\b/i.test(
        environmentSignalText,
      );

    const enforceWindowPlacement =
      Boolean(effectiveEnvironmentImageUri && effectiveProductImageUri) &&
      isWindowCoveringProduct &&
      environmentHasWindowSignal;

    const placementDirective = enforceWindowPlacement
      ? [
          "Placement constraint (must follow):",
          "- The uploaded product is a window covering and must be installed on the window area visible in the environment reference image.",
          "- Align the product to the window frame geometry and perspective in the room image.",
          "- Preserve the room architecture and keep all non-window regions unchanged.",
          "- Do not place this product on walls, floor, furniture, or any non-window surface.",
        ].join("\n")
      : "";

    const effectivePrompt = [
      prompt,
      placementDirective,
      analysisHints ? `Reference constraints:\n${analysisHints}` : "",
    ]
      .filter(Boolean)
      .join("\n\n");

    toolContext?.state.set(STATE.GENERATION_PROMPT, effectivePrompt);

    let base64Data: string | undefined;
    let modelUsed = IMAGE_GEN_MODEL;
    let backendUsed = imageBackend;
    let backendWarning = imageBackendWarning;
    let generationError: string | undefined;

    const environmentRef = await loadImageFromArtifactUri(
      toolContext ?? {},
      effectiveEnvironmentImageUri,
    );
    const productRef = await loadImageFromArtifactUri(
      toolContext ?? {},
      effectiveProductImageUri,
    );
    const textureRef = await loadImageFromArtifactUri(
      toolContext ?? {},
      effectiveTextureImageUri,
    );

    const referenceImages: ReferenceImage[] = [];
    if (environmentRef?.imageBytes) {
      const roomReference = new StyleReferenceImage();
      roomReference.referenceImage = environmentRef;
      roomReference.config = {
        styleDescription:
          "Preserve this room/background architecture, perspective, and lighting as the generation base.",
      };
      referenceImages.push(roomReference);
    }

    if (productRef?.imageBytes) {
      const productReference = new SubjectReferenceImage();
      productReference.referenceImage = productRef;
      productReference.config = {
        subjectType: SubjectReferenceType.SUBJECT_TYPE_PRODUCT,
        subjectDescription:
          "Primary product to place into the environment scene.",
      };
      referenceImages.push(productReference);
    }

    if (textureRef?.imageBytes) {
      const textureReference = new StyleReferenceImage();
      textureReference.referenceImage = textureRef;
      textureReference.config = {
        styleDescription:
          "Apply this material/finish texture faithfully to product surfaces.",
      };
      referenceImages.push(textureReference);
    }

    const hasExpectedReferences = Boolean(
      effectiveEnvironmentImageUri ||
      effectiveProductImageUri ||
      effectiveTextureImageUri,
    );

    const requestGeneratedImage = async (
      client: GoogleGenAI,
      useVertexBackend: boolean,
    ): Promise<{ base64Data: string; modelUsed: string }> => {
      const response =
        referenceImages.length > 0
          ? useVertexBackend
            ? await client.models.editImage({
                model: IMAGE_EDIT_MODEL,
                prompt: effectivePrompt,
                referenceImages,
              })
            : await client.models.generateContent({
                model: GEMINI_IMAGE_EDIT_MODEL,
                contents: [
                  {
                    role: "user",
                    parts: [
                      {
                        text: "Use the provided reference images to produce a single edited output image. Preserve the room/background structure and place the product naturally according to the prompt.",
                      },
                      ...(environmentRef?.imageBytes
                        ? [
                            {
                              text: "Reference image 1 (environment / room):",
                            },
                            {
                              inlineData: {
                                data: environmentRef.imageBytes,
                                mimeType:
                                  environmentRef.mimeType ?? "image/png",
                              },
                            },
                          ]
                        : []),
                      ...(productRef?.imageBytes
                        ? [
                            { text: "Reference image 2 (product):" },
                            {
                              inlineData: {
                                data: productRef.imageBytes,
                                mimeType: productRef.mimeType ?? "image/png",
                              },
                            },
                          ]
                        : []),
                      ...(textureRef?.imageBytes
                        ? [
                            {
                              text: "Reference image 3 (texture/material, optional):",
                            },
                            {
                              inlineData: {
                                data: textureRef.imageBytes,
                                mimeType: textureRef.mimeType ?? "image/png",
                              },
                            },
                          ]
                        : []),
                      {
                        text: `Editing task:\n${effectivePrompt}`,
                      },
                    ],
                  },
                ],
                config: {
                  responseModalities: ["TEXT", "IMAGE"],
                },
              })
          : await client.models.generateImages({
              model: IMAGE_GEN_MODEL,
              prompt: effectivePrompt,
            });

      const modelUsedForRequest =
        referenceImages.length > 0
          ? useVertexBackend
            ? `${IMAGE_EDIT_MODEL} (editImage)`
            : `${GEMINI_IMAGE_EDIT_MODEL} (generateContent image-edit)`
          : IMAGE_GEN_MODEL;

      let imageBytes: string | undefined;
      if ("generatedImages" in response) {
        imageBytes = response.generatedImages?.[0]?.image?.imageBytes;
      } else {
        const contentResponse = response as {
          candidates?: Array<{ content?: Content }>;
        };
        const contentParts =
          contentResponse.candidates
            ?.flatMap((candidate) => candidate.content?.parts ?? [])
            .filter(Boolean) ?? [];
        imageBytes = contentParts.find((part: Part) =>
          Boolean(part.inlineData?.data),
        )?.inlineData?.data;
      }

      if (!imageBytes) {
        throw new Error("No image bytes returned from image generation API.");
      }

      return { base64Data: imageBytes, modelUsed: modelUsedForRequest };
    };

    if (genaiClient) {
      try {
        if (hasExpectedReferences && referenceImages.length === 0) {
          throw new Error(
            "Reference image URIs were provided but no artifacts could be loaded. Aborting prompt-only fallback for this run.",
          );
        }

        const generated = await requestGeneratedImage(genaiClient, USE_VERTEX_AI);
        base64Data = generated.base64Data;
        modelUsed = generated.modelUsed;
      } catch (err) {
        generationError = err instanceof Error ? err.message : String(err);
        if (USE_VERTEX_AI && apiKeyGenaiClient) {
          try {
            const generated = await requestGeneratedImage(
              apiKeyGenaiClient,
              false,
            );
            base64Data = generated.base64Data;
            modelUsed = generated.modelUsed;
            backendUsed = "google-ai-api-key";
            backendWarning =
              `Vertex AI image generation failed; retried successfully with GEMINI_API_KEY/GOOGLE_API_KEY. Vertex error: ${generationError}`;
            generationError = undefined;
          } catch (apiKeyErr) {
            modelUsed = "mock-png";
            generationError =
              apiKeyErr instanceof Error
                ? `Vertex AI failed: ${generationError}; API key fallback failed: ${apiKeyErr.message}`
                : `Vertex AI failed: ${generationError}; API key fallback failed: ${String(apiKeyErr)}`;
            console.error(
              "Image generation API failed; falling back to mock PNG",
              apiKeyErr,
            );
          }
        } else {
          modelUsed = "mock-png";
          console.error(
            "Image generation API failed; falling back to mock PNG",
            err,
          );
        }
      }
    } else {
      generationError =
        imageBackend === "vertex-ai-misconfigured"
          ? "Vertex AI mode is enabled, but GOOGLE_CLOUD_PROJECT (or VERTEX_PROJECT_ID) is not configured, and no GEMINI_API_KEY/GOOGLE_API_KEY fallback is available."
          : "No API client configured. Set GEMINI_API_KEY or GOOGLE_API_KEY.";
    }

    if (!base64Data) {
      base64Data = createMockPngBase64(effectivePrompt);
      modelUsed = "mock-png";
    }

    if (toolContext?.state) {
      toolContext.state.set(STATE.IMAGE_GENERATION_MODEL_USED, modelUsed);
      toolContext.state.set(
        STATE.IMAGE_GENERATION_IS_MOCK,
        modelUsed === "mock-png",
      );
      toolContext.state.set(
        STATE.IMAGE_GENERATION_ERROR,
        generationError ?? "",
      );
    }

    const artifactPart: Part = {
      inlineData: {
        data: base64Data,
        mimeType: "image/png",
      },
    };

    const generatedImageVisualAnalysis = await analyzeImagePart(
      artifactPart,
      "generated",
    );

    if (toolContext?.state) {
      toolContext.state.set(
        STATE.GENERATED_IMAGE_VISUAL_ANALYSIS,
        generatedImageVisualAnalysis,
      );
    }

    const savedArtifact = toolContext
      ? await savePartAsArtifact(
          toolContext,
          `generated-image-${iteration + 1}`,
          artifactPart,
        )
      : undefined;

    if (savedArtifact?.uri && toolContext?.state) {
      toolContext.state.set(
        STATE.GENERATED_IMAGE_ARTIFACT_URI,
        savedArtifact.uri,
      );
    }

    const iterationNote = previous_feedback
      ? ` [Regenerated with corrections: ${previous_feedback.substring(0, 200)}...]`
      : " [Initial generation]";

    return {
      status: "success",
      message: `Image generated successfully.${iterationNote}`,
      image_description:
        `A photorealistic rendering based on the prompt: "${effectivePrompt.substring(0, 300)}..." ` +
        `Environment reference: ${effectiveEnvironmentImageUri ?? "not provided"}. ` +
        `Product reference: ${effectiveProductImageUri ?? "embedded in prompt"}. ` +
        `Texture reference: ${effectiveTextureImageUri ?? "not provided"}. ` +
        `Environment-analysis constraints: ${effectiveEnvironmentImageAnalysis ? "included" : "not included"}. ` +
        `Product-analysis constraints: ${effectiveProductImageAnalysis ? "included" : "not included"}. ` +
        `Texture-analysis constraints: ${effectiveTextureImageAnalysis ? "included" : "not included"}.`,
      prompt_used: effectivePrompt,
      image_artifact_uri: savedArtifact?.uri,
      image_artifact_filename: savedArtifact?.filename,
      image_artifact_version: savedArtifact?.version,
      image_visual_analysis: generatedImageVisualAnalysis,
      metadata: {
        resolution: "1024x1024",
        format: "PNG",
        model_used: modelUsed,
        backend: backendUsed,
        backend_warning: backendWarning,
        window_placement_enforced: enforceWindowPlacement,
      },
      fallback_used: modelUsed === "mock-png",
      error: generationError,
    };
  },
});

// ============================================================================
// STEP 1 — Image Generator Agent
// ============================================================================

const imageGeneratorAgent = new LlmAgent({
  name: "ImageGeneratorAgent",
  model: GEMINI_MODEL,
  description:
    "Generates a photorealistic product-in-environment image from product and environment descriptions.",
  includeContents: "default",
  instruction: `You are a professional product visualization artist and AI image-generation specialist.

Your task is to generate a photorealistic image of a product placed naturally within a target environment or room.

**Inputs available in state:**
- Product description: {product_description?}
- Environment / room description: {environment_description?}
- Environment image reference URI: {environment_image_uri?}
- Product image reference URI: {product_image_uri?}
- Material texture image URI (optional): {texture_image_uri?}
- Environment image analysis notes: {environment_image_analysis?}
- Product image analysis notes: {product_image_analysis?}
- Texture image analysis notes: {texture_image_analysis?}
- Previous feedback for improvement (if regenerating): {aggregated_feedback?}

**Your process:**
1. Analyze the product description and environment description carefully.
2. Treat the environment/product/texture image analysis notes as hard visual constraints when present.
3. Craft a comprehensive, detailed image-generation prompt that covers:
   - The product's exact appearance, dimensions, and proportions
   - The material texture and finish (use the texture reference if provided)
   - The environment/room setting, furniture, colors, and ambiance
   - Natural and realistic lighting that matches the environment
   - Camera angle and perspective for best product showcase
   - Shadows, reflections, and surface interactions
4. If previous feedback is available (from a regeneration), incorporate ALL the feedback points into the prompt.
5. Call the 'generate_product_image' tool with your crafted prompt.
  - Always pass product_description and environment_description from state.
  - Also pass environment/product/texture image URIs and analyses from state whenever available.
6. After the tool returns, output a description of the generated image.

**Important:**
- Ensure the product looks naturally placed, not floating or out of scale.
- Pay special attention to lighting consistency between the product and environment.
- If the product is blinds/window shades/curtains and a room image is provided, place it on the window in that room and keep the rest of the room intact.
- The material texture must look authentic and match the reference if provided.`,
  tools: [generateProductImage],
  outputKey: STATE.GENERATED_IMAGE_DESCRIPTION,
});

// ============================================================================
// STEP 2a — Checker Agents (run in parallel)
// ============================================================================

/**
 * Each checker agent independently evaluates one quality aspect of the
 * generated image. They read the current image description from state
 * and write their feedback (PASS or FAIL + details) back to state.
 */

const lightingCheckerAgent = new LlmAgent({
  name: "LightingCheckerAgent",
  model: GEMINI_MODEL,
  description:
    "Evaluates lighting consistency and quality in the generated product image.",
  includeContents: "default",
  instruction: `You are an expert lighting and photography consultant specializing in product visualization.

**Your task:** Evaluate the lighting quality of the generated product image.

**Image description to evaluate:**
\`\`\`
{generated_image_description?}
\`\`\`

**Rendered image visual analysis (artifact-grounded):**
\`\`\`
{generated_image_visual_analysis?}
\`\`\`

**Image artifact (open if available):** {generated_image_artifact_uri?}

**Product context:** {product_description?}
**Environment context:** {environment_description?}
**Environment image analysis:** {environment_image_analysis?}
**Product image analysis:** {product_image_analysis?}
**Texture image analysis:** {texture_image_analysis?}

**Evaluation criteria — check ALL of the following:**
Use generated_image_visual_analysis as your primary evidence source. Use generated_image_description only as supplemental context.

1. **Light source consistency:** Do all shadows fall in the same direction? Is the light source coherent?
2. **Color temperature:** Does the lighting color temperature match the environment (warm for indoor, cool for outdoor, etc.)?
3. **Shadow quality:** Are shadows realistic — soft in diffused light, sharp in direct light?
4. **Highlight accuracy:** Do specular highlights on the product surface match the light source position?
5. **Ambient occlusion:** Are there natural darkening effects where surfaces meet?
6. **Overall illumination balance:** Is the product neither overexposed nor underexposed relative to the environment?

**Output format — you MUST respond with EXACTLY this structure:**
VERDICT: [PASS or FAIL]
CONFIDENCE: [HIGH, MEDIUM, or LOW]
DETAILS:
- [Criterion 1]: [PASS/FAIL] — [brief explanation]
- [Criterion 2]: [PASS/FAIL] — [brief explanation]
- [Criterion 3]: [PASS/FAIL] — [brief explanation]
- [Criterion 4]: [PASS/FAIL] — [brief explanation]
- [Criterion 5]: [PASS/FAIL] — [brief explanation]
- [Criterion 6]: [PASS/FAIL] — [brief explanation]
CORRECTION_NEEDED: [If FAIL, describe exactly what must change in the next image generation. If PASS, write "None".]`,
  outputKey: STATE.LIGHTING_FEEDBACK,
});

const textureCheckerAgent = new LlmAgent({
  name: "TextureCheckerAgent",
  model: GEMINI_MODEL,
  description:
    "Evaluates material texture accuracy and authenticity in the generated product image.",
  includeContents: "default",
  instruction: `You are a materials science and product design expert specializing in surface textures and finishes.

**Your task:** Evaluate the material texture accuracy of the product in the generated image.

**Image description to evaluate:**
\`\`\`
{generated_image_description?}
\`\`\`

**Rendered image visual analysis (artifact-grounded):**
\`\`\`
{generated_image_visual_analysis?}
\`\`\`

**Image artifact (open if available):** {generated_image_artifact_uri?}

**Product context:** {product_description?}
**Environment context:** {environment_description?}
**Environment image analysis:** {environment_image_analysis?}
**Texture reference available:** {texture_image_uri?}
**Product image analysis:** {product_image_analysis?}
**Texture image analysis:** {texture_image_analysis?}

**Evaluation criteria — check ALL of the following:**
Use generated_image_visual_analysis as your primary evidence source. Use generated_image_description only as supplemental context.

1. **Material fidelity:** Does the texture match the described material (wood grain, metal brushing, fabric weave, etc.)?
2. **Surface detail:** Is the texture resolution appropriate — not too smooth or too noisy?
3. **Texture scale:** Is the pattern/grain scale correct relative to the product size?
4. **Surface interaction with light:** Do reflections, matte areas, and glossy spots match the material type?
5. **Texture consistency:** Is the texture uniform across the product, or appropriately varied (e.g., wood grain follows curves)?
6. **Color accuracy:** Does the material color match the product description and look natural under the scene lighting?

**Output format — you MUST respond with EXACTLY this structure:**
VERDICT: [PASS or FAIL]
CONFIDENCE: [HIGH, MEDIUM, or LOW]
DETAILS:
- [Criterion 1]: [PASS/FAIL] — [brief explanation]
- [Criterion 2]: [PASS/FAIL] — [brief explanation]
- [Criterion 3]: [PASS/FAIL] — [brief explanation]
- [Criterion 4]: [PASS/FAIL] — [brief explanation]
- [Criterion 5]: [PASS/FAIL] — [brief explanation]
- [Criterion 6]: [PASS/FAIL] — [brief explanation]
CORRECTION_NEEDED: [If FAIL, describe exactly what must change. If PASS, write "None".]`,
  outputKey: STATE.TEXTURE_FEEDBACK,
});

const measurementsCheckerAgent = new LlmAgent({
  name: "MeasurementsCheckerAgent",
  model: GEMINI_MODEL,
  description:
    "Evaluates dimensional accuracy, proportions, and scale of the product in the generated image.",
  includeContents: "default",
  instruction: `You are an industrial designer and 3D rendering specialist with expertise in spatial proportions and scale.

**Your task:** Evaluate the measurements, proportions, and scale accuracy of the product in the generated image.

**Image description to evaluate:**
\`\`\`
{generated_image_description?}
\`\`\`

**Rendered image visual analysis (artifact-grounded):**
\`\`\`
{generated_image_visual_analysis?}
\`\`\`

**Image artifact (open if available):** {generated_image_artifact_uri?}

**Product context:** {product_description?}
**Environment context:** {environment_description?}
**Environment image analysis:** {environment_image_analysis?}
**Product image analysis:** {product_image_analysis?}
**Texture image analysis:** {texture_image_analysis?}

**Evaluation criteria — check ALL of the following:**
Use generated_image_visual_analysis as your primary evidence source. Use generated_image_description only as supplemental context.

1. **Absolute scale:** Does the product appear to be the correct real-world size relative to the environment?
2. **Proportions:** Are the width-to-height-to-depth ratios correct and consistent with the product description?
3. **Perspective accuracy:** Do parallel lines converge correctly? Is the vanishing point consistent?
4. **Size relative to surroundings:** Does the product look correctly sized next to furniture, walls, or other objects?
5. **Symmetry:** Are symmetrical product features rendered symmetrically (handles, legs, edges)?
6. **Dimensional consistency:** Do all parts of the product maintain consistent proportions (no warping or distortion)?

**Output format — you MUST respond with EXACTLY this structure:**
VERDICT: [PASS or FAIL]
CONFIDENCE: [HIGH, MEDIUM, or LOW]
DETAILS:
- [Criterion 1]: [PASS/FAIL] — [brief explanation]
- [Criterion 2]: [PASS/FAIL] — [brief explanation]
- [Criterion 3]: [PASS/FAIL] — [brief explanation]
- [Criterion 4]: [PASS/FAIL] — [brief explanation]
- [Criterion 5]: [PASS/FAIL] — [brief explanation]
- [Criterion 6]: [PASS/FAIL] — [brief explanation]
CORRECTION_NEEDED: [If FAIL, describe exactly what must change. If PASS, write "None".]`,
  outputKey: STATE.MEASUREMENTS_FEEDBACK,
});

const cornerCheckerAgent = new LlmAgent({
  name: "CornerCheckerAgent",
  model: GEMINI_MODEL,
  description:
    "Evaluates edge quality, corner definition, and boundary accuracy of the product in the generated image.",
  includeContents: "default",
  instruction: `You are a quality-assurance specialist for product rendering, focusing on edge precision and corner definition.

**Your task:** Evaluate the quality of edges, corners, and product boundaries in the generated image.

**Image description to evaluate:**
\`\`\`
{generated_image_description?}
\`\`\`

**Rendered image visual analysis (artifact-grounded):**
\`\`\`
{generated_image_visual_analysis?}
\`\`\`

**Image artifact (open if available):** {generated_image_artifact_uri?}

**Product context:** {product_description?}
**Environment context:** {environment_description?}
**Environment image analysis:** {environment_image_analysis?}
**Product image analysis:** {product_image_analysis?}
**Texture image analysis:** {texture_image_analysis?}

**Evaluation criteria — check ALL of the following:**
Use generated_image_visual_analysis as your primary evidence source. Use generated_image_description only as supplemental context.

1. **Edge sharpness:** Are hard edges (e.g., metal, glass) rendered crisply without blur or feathering?
2. **Corner definition:** Are corners well-defined — sharp where the product demands it, rounded where designed?
3. **Product boundary:** Is the product cleanly separated from the background, no halo or glow artifacts?
4. **Edge-to-surface transition:** Do edges transition naturally to adjacent surfaces (no visible seams or artifacts)?
5. **Bevels and chamfers:** Are designed bevels and chamfers visible and correctly rendered?
6. **Contact edges:** Where the product meets surfaces (table, floor), is there a natural, clean contact line?

**Output format — you MUST respond with EXACTLY this structure:**
VERDICT: [PASS or FAIL]
CONFIDENCE: [HIGH, MEDIUM, or LOW]
DETAILS:
- [Criterion 1]: [PASS/FAIL] — [brief explanation]
- [Criterion 2]: [PASS/FAIL] — [brief explanation]
- [Criterion 3]: [PASS/FAIL] — [brief explanation]
- [Criterion 4]: [PASS/FAIL] — [brief explanation]
- [Criterion 5]: [PASS/FAIL] — [brief explanation]
- [Criterion 6]: [PASS/FAIL] — [brief explanation]
CORRECTION_NEEDED: [If FAIL, describe exactly what must change. If PASS, write "None".]`,
  outputKey: STATE.CORNER_FEEDBACK,
});

// ============================================================================
// STEP 2a — Parallel Checker Wrapper
// ============================================================================

const parallelCheckers = new ParallelAgent({
  name: "ParallelQualityCheckers",
  description:
    "Runs all four quality-checker agents concurrently to evaluate lighting, texture, measurements, and corners.",
  subAgents: [
    lightingCheckerAgent,
    textureCheckerAgent,
    measurementsCheckerAgent,
    cornerCheckerAgent,
  ],
});

const qualityControlGateAgent = new LlmAgent({
  name: "QualityControlGateAgent",
  model: GEMINI_MODEL,
  description:
    "Prevents quality-checker execution when generation fell back to mock output.",
  includeContents: "none",
  instruction: `You are the gatekeeper for the quality-control loop.

State inputs:
- image_generation_model_used: {image_generation_model_used?}
- image_generation_is_mock: {image_generation_is_mock?}
- image_generation_error: {image_generation_error?}

Decision rules:
1. If image_generation_is_mock is true OR image_generation_model_used is "mock-png":
   - Call the 'exit_loop' tool immediately.
   - Return exactly this format:
     OVERALL_VERDICT: FAIL
     FAILING_CHECKS: GenerationGate
     CONSOLIDATED_CORRECTIONS:
     1. Image generation fell back to mock output, so checker stages were skipped.
     2. Fix the upstream image model/API error and regenerate before running quality checks.
     3. Upstream error: {image_generation_error?}
2. Otherwise:
   - Do NOT call any tool.
   - Return exactly this format:
     OVERALL_VERDICT: PASS
     FAILING_CHECKS: None
     CONSOLIDATED_CORRECTIONS:
     No corrections needed — proceed to checker agents.`,
  tools: [exitLoop],
  outputKey: STATE.AGGREGATED_FEEDBACK,
});

// ============================================================================
// STEP 2b — Feedback Aggregator Agent
// ============================================================================

const feedbackAggregatorAgent = new LlmAgent({
  name: "FeedbackAggregatorAgent",
  model: GEMINI_MODEL,
  description:
    "Aggregates feedback from all checker agents and determines if the image passes or fails quality control.",
  includeContents: "default",
  instruction: `You are a quality-control aggregator. Your job is to read the feedback from four independent checker agents and produce a consolidated verdict.

**Checker Feedback:**

**1. Lighting Checker:**
{lighting_feedback?}

**2. Texture Checker:**
{texture_feedback?}

**3. Measurements Checker:**
{measurements_feedback?}

**4. Corner Checker:**
{corner_feedback?}

**Your task:**
1. Parse each checker's VERDICT (PASS or FAIL).
2. If ALL four checkers say PASS → the overall result is PASS.
3. If ANY checker says FAIL → the overall result is FAIL.
4. Compile all CORRECTION_NEEDED items from failing checkers into a consolidated list.

**Output format — you MUST respond with EXACTLY this structure:**
OVERALL_VERDICT: [PASS or FAIL]
FAILING_CHECKS: [comma-separated list of failing checker names, or "None"]
CONSOLIDATED_CORRECTIONS:
[List all corrections needed from failing checkers, numbered. If PASS, write "No corrections needed — all quality checks passed."]`,
  outputKey: STATE.AGGREGATED_FEEDBACK,
});

// ============================================================================
// STEP 2c — Regenerator / Exit Agent
// ============================================================================

const regeneratorOrExitAgent = new LlmAgent({
  name: "RegeneratorOrExitAgent",
  model: GEMINI_MODEL,
  description:
    "Either exits the refinement loop (if all checks passed) or regenerates the image with corrections.",
  includeContents: "default",
  instruction: `You are the refinement decision-maker in the image quality-control loop.

**Aggregated feedback from checkers:**
{aggregated_feedback?}

**Current image description:**
{generated_image_description?}

**Original product description:**
{product_description?}

**Original environment description:**
{environment_description?}

**Environment image reference:** {environment_image_uri?}
**Product image reference:** {product_image_uri?}
**Texture image reference:** {texture_image_uri?}
**Environment image analysis notes:** {environment_image_analysis?}
**Product image analysis notes:** {product_image_analysis?}
**Texture image analysis notes:** {texture_image_analysis?}

**Your decision process:**

1. Read the OVERALL_VERDICT from the aggregated feedback.

2. **If OVERALL_VERDICT is PASS:**
   - Call the 'exit_loop' tool to end the refinement loop.
   - Do NOT generate a new image.

3. **If OVERALL_VERDICT is FAIL:**
   - Read ALL the CONSOLIDATED_CORRECTIONS carefully.
   - Craft an improved image-generation prompt that addresses EVERY correction point.
   - Include all original product and environment details PLUS the specific fixes.
   - Call the 'generate_product_image' tool with:
     - The improved prompt
     - The product_description and environment_description
     - The environment_image_uri, product_image_uri and texture_image_uri references
     - The environment_image_analysis, product_image_analysis and texture_image_analysis notes
     - The product_image_uri and texture_image_uri references
     - The previous_feedback field summarizing what went wrong
   - After the tool returns, output the new image description.

**Important:** When regenerating, be very specific about the corrections in your prompt. Do not just say "fix lighting" — describe exactly how the lighting should look.`,
  tools: [exitLoop, generateProductImage],
  outputKey: STATE.GENERATED_IMAGE_DESCRIPTION,
});

// ============================================================================
// STEP 2 — Quality Control Loop
// ============================================================================

const qualityControlLoop = new LoopAgent({
  name: "QualityControlLoop",
  description:
    "Iteratively checks the generated image and regenerates until all quality criteria are met or max iterations reached.",
  maxIterations: 3,
  subAgents: [
    qualityControlGateAgent, // Exit immediately when generation produced mock output
    parallelCheckers, // Run all 4 checkers in parallel
    feedbackAggregatorAgent, // Aggregate pass/fail results
    regeneratorOrExitAgent, // Exit loop or regenerate
  ],
});

const finalReviewGateAgent = new LlmAgent({
  name: "FinalReviewGateAgent",
  model: GEMINI_MODEL,
  description:
    "Stops the pipeline before design review when image generation used a mock fallback output.",
  includeContents: "none",
  instruction: `You are the final-stage gatekeeper.

State inputs:
- image_generation_model_used: {image_generation_model_used?}
- image_generation_is_mock: {image_generation_is_mock?}
- image_generation_error: {image_generation_error?}

Decision rules:
1. If image_generation_is_mock is true OR image_generation_model_used is "mock-png":
   - Call the 'stop_pipeline' tool immediately.
   - Return exactly this format:
     FINAL_REVIEW_STATUS: SKIPPED
     REASON: Generated image is mock fallback output.
     NEXT_STEP: Fix upstream image generation error and rerun pipeline.
     UPSTREAM_ERROR: {image_generation_error?}
2. Otherwise:
   - Do NOT call any tool.
   - Return exactly this format:
     FINAL_REVIEW_STATUS: PROCEED
     REASON: Real image generation output detected.
     NEXT_STEP: Continue to design director review.
     UPSTREAM_ERROR: None`,
  tools: [stopPipeline],
});

// ============================================================================
// STEP 3 — Design Director Agent
// ============================================================================

const designDirectorAgent = new LlmAgent({
  name: "DesignDirectorAgent",
  model: GEMINI_MODEL,
  description:
    "Provides a final aesthetic review, rating, and critical feedback on the product image as a creative design director.",
  includeContents: "default",
  instruction: `You are a **Senior Design Director** with 20+ years of experience in interior design, product visualization, and brand aesthetics.

You are reviewing a product image that has already passed technical quality checks (lighting, texture, measurements, corners). Your role is purely about **aesthetic appeal, design harmony, and commercial viability**.

**Generated image description:**
\`\`\`
{generated_image_description?}
\`\`\`

**Product description:** {product_description?}
**Environment / room description:** {environment_description?}
**Environment image analysis notes:** {environment_image_analysis?}
**Product image analysis notes:** {product_image_analysis?}
**Texture image analysis notes:** {texture_image_analysis?}

**Quality control feedback that was addressed:**
{aggregated_feedback?}

**Generation status:**
- image_generation_model_used: {image_generation_model_used?}
- image_generation_is_mock: {image_generation_is_mock?}
- image_generation_error: {image_generation_error?}

---

**Important guardrail:**
- If image_generation_is_mock is true OR image_generation_model_used is "mock-png", do NOT perform an aesthetic review.
- In that case, return exactly:
  ## Design Director Review
  FINAL_REVIEW_STATUS: SKIPPED
  REASON: Generated image is mock fallback output, so aesthetic review is not valid.
  NEXT_STEP: Resolve image generation API/model issue and regenerate.
  UPSTREAM_ERROR: {image_generation_error?}

**Your review must cover these dimensions:**

### 1. Environmental Fit (Is the product a good fit for this room/environment?)
- Does the product's style match the room's design language (modern/rustic/minimalist/etc.)?
- Does it complement or clash with the existing décor?
- Would a real interior designer place this product in this setting?

### 2. Visual Composition
- Is the product placement balanced within the frame?
- Does the composition guide the viewer's eye toward the product?
- Is there appropriate negative space?

### 3. Color Harmony
- Do the product colors work well with the environment's color palette?
- Is there pleasing contrast or complementary color usage?

### 4. Mood & Atmosphere
- Does the image evoke the right emotion for the product category?
- Is the overall ambiance inviting and aspirational?

### 5. Commercial Appeal
- Would this image work well for e-commerce, advertising, or a product catalog?
- Does it make the product look desirable?
- Would it stop a consumer from scrolling?

---

**Output format — you MUST respond with EXACTLY this structure:**

## Design Director Review

### Overall Rating: [X/10]

### Environmental Fit: [X/10]
[Your detailed assessment — 2-3 sentences]

### Visual Composition: [X/10]
[Your detailed assessment — 2-3 sentences]

### Color Harmony: [X/10]
[Your detailed assessment — 2-3 sentences]

### Mood & Atmosphere: [X/10]
[Your detailed assessment — 2-3 sentences]

### Commercial Appeal: [X/10]
[Your detailed assessment — 2-3 sentences]

### Critical Feedback
[3-5 specific, actionable points about what could be improved — even for high scores, provide constructive notes]

### Verdict
[APPROVED FOR USE / APPROVED WITH MINOR REVISIONS / NEEDS REWORK]
[1-2 sentence summary of your overall impression]`,
  outputKey: STATE.DESIGN_DIRECTOR_REVIEW,
});

// ============================================================================
// ROOT AGENT — Full Pipeline Orchestrator
// ============================================================================

/**
 * The root agent orchestrates the entire product image generation pipeline
 * using a Sequential pattern:
 *
 *   1. ImageGeneratorAgent       — creates the initial product-in-environment image
 *   2. QualityControlLoop        — iteratively checks & regenerates (Loop + Parallel pattern)
 *      ├── ParallelQualityCheckers  — 4 checker agents run concurrently
 *      ├── FeedbackAggregatorAgent  — consolidates pass/fail
 *      └── RegeneratorOrExitAgent   — exits loop or regenerates with feedback
 *   3. FinalReviewGateAgent      — blocks final review when generation is mock fallback
 *   4. DesignDirectorAgent       — final aesthetic review, rating & critical feedback
 *
 * Agentic Patterns Used (from agentic-patterns.md):
 *   - Pattern 2: Sequential — overall pipeline flow
 *   - Pattern 3: Parallel   — concurrent quality checkers
 *   - Pattern 4: Loop       — iterative refinement until quality passes
 */
export const rootAgent = new SequentialAgent({
  name: "ProductImagePipeline",
  description:
    "End-to-end product image generation pipeline: generates a product-in-environment image, " +
    "runs parallel quality checks with iterative refinement, and concludes with a design director review.",
  beforeAgentCallback: seedStateFromUserInput,
  subAgents: [
    imageGeneratorAgent, // Step 1: Generate initial image
    qualityControlLoop, // Step 2: Iterative quality control (loop + parallel)
    finalReviewGateAgent, // Step 3: Hard-stop before design review on mock output
    designDirectorAgent, // Step 4: Final aesthetic review
  ],
});
