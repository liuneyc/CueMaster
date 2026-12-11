export class RequestError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

export async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new RequestError(
      response.status,
      typeof body.detail === "string" ? body.detail : "仿真请求失败，请重试。",
    );
  }
  return response.json();
}
