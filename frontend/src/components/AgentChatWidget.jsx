import { useState } from "react";

export default function AgentChatWidget({ activeReview, onAskQuestion, asking }) {
  const [isOpen, setIsOpen] = useState(false);
  const [questionText, setQuestionText] = useState("");

  const chatHistory = activeReview?.chat_history || [];

  async function handleSubmit(e) {
    e.preventDefault();
    const q = questionText.trim();
    if (!q || !activeReview || asking) return;
    await onAskQuestion(activeReview.review_id, q);
    setQuestionText("");
  }

  return (
    <div className="chatbot-anchor">
      {isOpen && (
        <section
          id="agent-chat-drawer"
          role="region"
          aria-label="Ask the agent"
          className="chatbot-drawer"
        >
          <header className="chatbot-header">
            <div>
              <strong>Ask Agent</strong>
              <span className="chatbot-sub">
                {activeReview
                  ? `Task ${activeReview.task_id} · ${activeReview.stage}`
                  : "No active review selected"}
              </span>
            </div>
            <button
              type="button"
              className="chatbot-close"
              onClick={() => setIsOpen(false)}
              aria-label="Close chat panel"
            >
              ✕
            </button>
          </header>

          <div className="chatbot-messages">
            {!activeReview ? (
              <p className="empty-inline">
                Select or trigger a review item to ask clarifying questions before deciding.
              </p>
            ) : chatHistory.length === 0 ? (
              <p className="empty-inline">
                Ask anything about this decision (e.g., “Why did t1 fail?” or “What rows are affected?”).
              </p>
            ) : (
              chatHistory.map((msg, idx) => (
                <div
                  key={idx}
                  className={`chat-bubble ${msg.role === "human" ? "chat-human" : "chat-agent"}`}
                >
                  <span className="chat-role">{msg.role === "human" ? "You" : "Agent"}</span>
                  <p>{msg.message}</p>
                </div>
              ))
            )}
          </div>

          <form className="chatbot-form" onSubmit={handleSubmit}>
            <label htmlFor="floating-chat-input" className="visually-hidden">
              Ask the agent a clarifying question
            </label>
            <input
              id="floating-chat-input"
              name="question"
              type="text"
              value={questionText}
              onChange={(e) => setQuestionText(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && e.nativeEvent.isComposing) {
                  e.preventDefault();
                }
              }}
              placeholder={
                activeReview ? "Ask the agent..." : "Select a review first..."
              }
              disabled={!activeReview || asking}
            />
            <button
              type="submit"
              className="btn btn-mint"
              disabled={!activeReview || asking || !questionText.trim()}
            >
              {asking ? "..." : "Send"}
            </button>
          </form>
        </section>
      )}

      <button
        type="button"
        className="chatbot-fab"
        aria-expanded={isOpen}
        aria-controls="agent-chat-drawer"
        onClick={() => setIsOpen((prev) => !prev)}
      >
        <span>{isOpen ? "Close Chat" : "Ask Agent"}</span>
        {chatHistory.length > 0 && (
          <span className="chatbot-badge">{chatHistory.length}</span>
        )}
      </button>
    </div>
  );
}
